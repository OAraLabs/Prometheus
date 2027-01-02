"""FastAPI server for Mission Control.

Serves REST endpoints on port 8005 and mounts static files for the UI.
Run alongside the main Prometheus process, not as a replacement.

Usage:
    from prometheus.web.server import create_app, start_web
    app = create_app(config, signal_bus, session_mgr, telemetry, ...)
    await start_web(app, host="127.0.0.1", port=8005)
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
import weakref
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request, Response
from starlette.background import BackgroundTask
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from prometheus.web import hello as hello_mod
from prometheus.web.bind import DEFAULT_BIND
from prometheus.web.loopback import is_loopback_host_header, is_same_machine
from prometheus.web.route_access import is_scoped_allowed, is_studio_only_allowed, is_upload_only_allowed
from prometheus.web.public_routes import is_public_route
from prometheus.web.pause_routes import paused_response, register_pause_routes
from prometheus.web.serving import bound_port
from prometheus.web.session_scope import (
    APPROVAL_SIGNAL_TYPES,
    Scope,
    SessionAccess,
    scope_for,
    session_exists,
)
from prometheus.web.strict_query import StrictQueryRoute

from prometheus.config import api_token as api_token_module
from prometheus.config import local_pairing
from prometheus.config.device_store import registry_platform
from prometheus.config.node_identity import get_instance_id, get_node_pubkey, identity_fields
from prometheus.config.paths import get_wiki_root
from prometheus.engine import pause as pause_state
from prometheus.context.environment import (
    booted_from as _booted_from,
    deployment_freshness,
    git_head_sha,
    is_source_checkout,
    runtime_report as _runtime_report,
)
from prometheus.version import package_version

logger = logging.getLogger(__name__)

# Cap on the coding diff payload (matches the files-preview 256 KB cap).
_CODING_DIFF_CAP = 256 * 1024

# Cap on GET /api/soul. A generated SOUL.md is a few KB; one past this is refused unread.
SOUL_MAX_BYTES = 256 * 1024

# Owner-only multipart video upload cap for remote Beacon Screen Lasso recordings.
_MAX_VIDEO_UPLOAD_BODY_BYTES = 150 * 1024 * 1024


def _yaml_block(lines: list[str], lo: int, hi: int, key: str
                ) -> tuple[int, int, int] | None:
    """Locate ``key`` at the top level of the window ``lines[lo:hi]``.

    Returns ``(line_index, block_end, indent)`` or None. The block ends at the
    next non-blank, non-comment line indented at or above ``key``'s own level.
    """
    level: int | None = None
    for i in range(lo, hi):
        stripped = lines[i].lstrip()
        if not stripped.strip() or stripped.startswith("#"):
            continue
        indent = len(lines[i]) - len(stripped)
        if level is None:
            level = indent
        if indent < level:
            break
        if indent > level:
            continue
        if stripped.split(":", 1)[0].strip().strip('"\'') != key:
            continue
        end = hi
        for j in range(i + 1, hi):
            s2 = lines[j].lstrip()
            if not s2.strip() or s2.startswith("#"):
                continue
            if len(lines[j]) - len(s2) <= level:
                end = j
                break
        return i, end, level
    return None


def _insert_in_block(
    lines: list[str], lo: int, hi: int, parent_indent: int, rest: "list[str]", literal: str
) -> str:
    """Add the key path *rest* inside the section whose body is ``lines[lo:hi]``.

    It goes after the section's last real line, not at ``hi``: the blank line and
    comment that open the NEXT section sit between the two and belong to it. It
    takes the indentation the section's own keys already use (two spaces deeper
    than the section when it has none yet).
    """
    child = parent_indent + 2
    last = lo
    first_seen = False
    for j in range(lo, hi):
        stripped = lines[j].lstrip()
        if not stripped.strip() or stripped.startswith("#"):
            continue
        if not first_seen:
            child = len(lines[j]) - len(stripped)
            first_seen = True
        last = j + 1
    block: list[str] = []
    pad = " " * child
    for key in rest[:-1]:
        block.append(f"{pad}{key}:\n")
        pad += "  "
    block.append(f"{pad}{rest[-1]}: {literal}\n")
    head = lines[:last]
    if head and not head[-1].endswith("\n"):
        head[-1] += "\n"
    return "".join(head + block + lines[last:])


def _set_yaml_scalar_preserving_comments(
    text: str, path_keys: "list[str]", literal: str
) -> str:
    """Return ``text`` with one nested scalar set, everything else byte-identical.

    WHY THIS EXISTS. `PUT /api/tools/deferred` used to persist by round-tripping
    the whole file::

        on_disk = yaml.safe_load(fh)
        on_disk[...]["enabled"] = normalized
        yaml.dump(on_disk, fh, ...)

    `safe_load` returns plain dicts and lists. Comments are not part of that
    representation, so they are not lost at dump time — they were already gone
    at load time, and `yaml.dump` faithfully wrote back everything it was given.
    Measured against the shipped template: **713 comment lines to 0, 61,504
    bytes to 9,937**, from one toggle of one boolean.

    The template's comments are not decoration. They carry the reasoning for
    denied_paths being absolute-only, for the workspace_root speed-bump caveat,
    for which defaults are load-bearing — the things an operator needs at the
    moment they are editing that line.

    So this edits TEXT, not a parsed document: find the line, replace the
    scalar, leave every other byte alone. A trailing comment on the edited line
    is preserved too.

    If the key path does not exist, the missing levels are appended rather than
    threaded in — appending cannot disturb what is already there, and a config
    that never mentioned the key has no comments attached to it to preserve.
    "Appended" means at the end of the SECTION that does exist: a path whose
    first levels are present goes inside the last of them (see
    :func:`_insert_in_block`). It used to go at the end of the FILE, indented,
    which attaches it to whichever section happens to be last. The edit is only
    as good as the section it names, so a caller that writes must still re-parse
    the result before it trusts it (both do).
    """
    lines = text.splitlines(keepends=True)
    lo, hi, indent = 0, len(lines), -1

    for depth, key in enumerate(path_keys):
        found = _yaml_block(lines, lo, hi, key)
        if found is None and depth:
            return _insert_in_block(lines, lo, hi, indent, path_keys[depth:], literal)
        if found is None:
            # Append the remaining path as a fresh block at the end of file.
            tail = "" if not lines or lines[-1].endswith("\n") else "\n"
            pad = " " * (indent + 2) if depth else ""
            block = []
            for k in path_keys[depth:-1]:
                block.append(f"{pad}{k}:\n")
                pad += "  "
            block.append(f"{pad}{path_keys[-1]}: {literal}\n")
            return text + tail + "".join(block)
        i, hi, indent = found
        if depth == len(path_keys) - 1:
            line = lines[i]
            body = line.rstrip("\n")
            # Keep any trailing comment: `enabled: false   # why` stays annotated.
            comment = ""
            in_quote = ""
            for pos, ch in enumerate(body):
                if in_quote:
                    if ch == in_quote:
                        in_quote = ""
                elif ch in "\"'":
                    in_quote = ch
                elif ch == "#" and pos and body[pos - 1] in " \t":
                    comment = body[pos:]
                    break
            newline = "\n" if line.endswith("\n") else ""
            spacing = "  " if comment else ""
            lines[i] = f"{' ' * indent}{key}: {literal}{spacing}{comment}{newline}"
            return "".join(lines)
        lo = i + 1

    return text  # unreachable for a non-empty path


def _load_coding_report(output_file: "Path") -> dict | None:
    """Parse a coding run's final JSON report from its managed-task output file.

    The ``oara code`` subprocess prints exactly one JSON object (the run
    report) to stdout at the end; while running, the file holds no such object.
    Returns the LAST balanced top-level ``{...}`` that parses to a dict with a
    ``status`` field, or ``None`` if no report has been written yet.
    """
    import json as _json

    try:
        text = output_file.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # Scan from the end for a line-anchored object, then the whole-text fallback.
    candidates: list[str] = []
    idx = text.rfind("\n{")
    if idx >= 0:
        candidates.append(text[idx + 1 :].strip())
    stripped = text.strip()
    if stripped.startswith("{"):
        candidates.append(stripped)
    for cand in candidates:
        try:
            obj = _json.loads(cand)
        except (ValueError, TypeError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("status"), str):
            return obj
    return None


def _coding_sandbox_root() -> "Path":
    """The directory API-launched coding runs clone into (~/.prometheus/coding)."""
    from prometheus.config.paths import get_data_dir

    return (get_data_dir().parent / "coding").resolve()


# ── Loop Manager project files (feat/loop-file-endpoint) — NARROW write expansion ──
# The daemon may read/write ONLY these basenames, ONLY at the top level of an existing git
# repo, validated by the SAME check POST /api/code uses (_resolve_coding_repo). This is the
# deliberate, scoped widening that lets a REMOTE Beacon (e.g. on a Mac) edit a project's
# TASKS.md/LOOP.md/PROGRESS.md that live on the daemon host. Every rejection is specific —
# no generic "could not write" (that swallowed error is what made the original bug hard to
# diagnose). This does NOT touch /api/files or its ~/.prometheus/workspace sandbox.
_PROJECT_FILES = ("TASKS.md", "LOOP.md", "PROGRESS.md")


def _resolve_coding_repo(repo: str) -> Path:
    """The SINGLE coding-repo validator, shared by POST /api/code and /api/project-file (one
    validator, reused — not a second one). Resolve the path; assert it exists and is a git
    repo. Raises ``ValueError`` with a SPECIFIC reason."""
    repo = (repo or "").strip()
    if not repo:
        raise ValueError("repo path is required")
    repo_path = Path(repo).expanduser()
    if not repo_path.exists():
        raise ValueError(f"path does not exist: {repo}")
    if not (repo_path / ".git").exists():
        raise ValueError(f"not a git repository (no .git): {repo}")
    return repo_path


def _resolve_project_file(repo: str, name: str) -> Path:
    """Resolve a Loop Manager project file to its absolute path under the repo root, enforcing
    the NARROW scope. Raises ``ValueError`` with a SPECIFIC reason for each rejection: blank or
    sub-path ``name``, disallowed basename, and — via :func:`_resolve_coding_repo` — missing
    path / non-git-repo. Never widens past the three allowlisted files at the repo top level."""
    name = (name or "").strip()
    if not name:
        raise ValueError("name is required")
    if name != Path(name).name or name in ("..", "."):
        raise ValueError(f"name must be a top-level filename, not a path: {name!r}")
    if name not in _PROJECT_FILES:
        raise ValueError(f"filename not permitted (only {', '.join(_PROJECT_FILES)}): {name!r}")
    repo_path = _resolve_coding_repo(repo)
    target = repo_path / name
    # Defense in depth: the resolved target must sit DIRECTLY in the repo root (so a symlink at
    # <repo>/TASKS.md can't redirect a write outside the repo).
    if target.resolve().parent != repo_path.resolve():
        raise ValueError(f"path does not resolve to the repo root: {name!r}")
    return target


def _routed_path(scope: dict[str, Any]) -> str:
    """The path the router dispatches on: ``scope["path"]`` less any
    ``root_path`` prefix, the same derivation Starlette's routing uses. Never
    ``request.url`` — that is rebuilt from the client's Host header."""
    path: str = scope["path"]
    root_path: str = scope.get("root_path", "")
    if root_path and path.startswith(root_path):
        if path == root_path:
            return ""
        if path[len(root_path)] == "/":
            return path[len(root_path):]
    return path



def _wire_is_trusted(part: Any) -> bool:
    """``is_trusted`` as the history API reports a row.

    The flag says whether INJECTED material may be read as instructions; the
    model only ever sees it on a user-role turn of non-user provenance
    (engine/messages._needs_banner). Nothing sets it on the model's own replies,
    so every assistant row since 2026-06-10 is stored with the dataclass default,
    False, and Beacon badged every reply "untrusted". An assistant row of user
    provenance, a reply in an ordinary exchange, is reported trusted. Every
    other row is reported as stored: a tool result or an injected turn keeps
    its False.
    """
    if getattr(part, "role", None) == "assistant" and (getattr(part, "provenance", "user") or "user") == "user":
        return True
    return bool(getattr(part, "is_trusted", True))


def create_app(
    config: dict[str, Any],
    signal_bus: Any | None = None,
    session_mgr: Any | None = None,
    telemetry: Any | None = None,
    skill_registry: Any | None = None,
    profile_store: Any | None = None,
    profile_state: Any | None = None,
    lcm_engine: Any | None = None,
    agent_loop: Any | None = None,
    approval_queue: Any | None = None,
    model_router: Any | None = None,
    static_dir: str | Path | None = None,
    boot_sha: str = "unknown",
    skill_creator: Any | None = None,
    device_store: Any | None = None,
    detected_context_size: int | None = None,
    local_model: str | None = None,
    detected_kv_cache: dict[str, Any] | None = None,
    backend_registry: Any | None = None,
    computer_integration: Any | None = None,
    computer_runner: Any | None = None,
    hold_lifts: Any | None = None,
) -> FastAPI:
    """Create the FastAPI application with all routes.

    *detected_context_size* is the window the local inference server actually
    reported at boot (llama.cpp ``/props`` n_ctx) and *local_model* is the
    model it reported it for. Together they are what this layer was missing:
    with no resolved budget in scope, /api/lcm carried a hardcoded literal.
    Both default to None so a bare create_app() in a test still builds — the
    context surfaces then report ``source: "config"`` or ``"unknown"``, which
    is true.
    """

    _api_token = config.get("web", {}).get("api_token") or os.environ.get("PROMETHEUS_API_TOKEN", "")
    app = FastAPI(
        title="Prometheus Mission Control",
        version=package_version(),
        docs_url=None if _api_token else "/docs",
        redoc_url=None if _api_token else "/redoc",
        openapi_url=None if _api_token else "/openapi.json",
    )
    # A mistyped query parameter must be an error, not a right-looking answer to a question
    # nobody asked. Set BEFORE any route is registered; /docs and the StaticFiles mount are
    # already in place and are deliberately untouched. See web/strict_query.py.
    app.router.route_class = StrictQueryRoute

    _start_time = time.time()

    # CORS: a web page may read this API only from an origin the owner listed (web.cors.allowed_origins) or
    # from a registered extension (web.cors.extension_ids plus the upload-only devices' extension ids). Never
    # a wildcard. web/cors.py; the registry is read on every request, so a revoked device drops its origin.
    from prometheus.web.cors import AllowlistCORSMiddleware, CorsPolicy, scope_local_ip

    def _registered_extension_ids() -> set[str]:
        store = _device_store_holder[0]
        return store.uploader_extension_ids() if store is not None else set()

    _cors_policy = CorsPolicy.from_config(config, registered_extension_ids=_registered_extension_ids)
    for _problem in _cors_policy.problems:
        logger.warning("web.cors: %s", _problem)
    app.add_middleware(AllowlistCORSMiddleware, policy=_cors_policy)

    # ── Device registry (GRAFT-MOBILE-BRIDGE 1) ─────────────────────
    # The launcher passes a shared DeviceStore (same instance as the WS
    # bridge, so revocation and last_seen agree). Bare create_app() leaves it
    # None: the middleware then simply rejects device tokens (verify_token
    # treats store=None as "no registry"), and only the /api/devices routes
    # create one on demand — a unit-test construction never touches the
    # filesystem unless it exercises the device surface itself.
    _device_store_holder: list[Any] = [device_store]

    def _devices() -> Any:
        return _device_store_holder[0]

    def _devices_or_create() -> Any:
        if _device_store_holder[0] is None:
            from prometheus.config.device_store import DeviceStore

            _device_store_holder[0] = DeviceStore()
        return _device_store_holder[0]

    # A device the operator HOLDS to a profile holds every run under its sessions to that profile
    # (PUT /api/devices/{id}/profile). The one profile state the loops resolve through reads the holds here.
    if profile_state is not None and hasattr(profile_state, "session_hold"):
        profile_state.session_hold = lambda session_id: _devices_or_create().session_hold(session_id)

    # ── Device scoping ───────────────────────────────────────────────
    # A device token sees and manages only the sessions that device owns; the
    # global token (and a daemon with auth off) is unrestricted. The rule lives
    # in web/session_scope.py and is shared with the WebSocket bridge. Here:
    #   * every route with a {session_id} path parameter is guarded by ONE
    #     router-level dependency — a session route added tomorrow is covered
    #     without anyone remembering to;
    #   * routes that carry a session id in a body or query, or that return
    #     conversation content across sessions, call _access themselves.
    # "Not yours" is a 404 identical to "not there": no oracle for session ids.
    def _conversation_store() -> Any:
        _lcm = getattr(app.state, "lcm_engine", None)
        return _lcm.conversation_store if _lcm is not None else None

    _access = SessionAccess(
        _devices_or_create,
        lambda sid: session_exists(session_mgr, _conversation_store(), sid),
    )

    def _scope(request: Request) -> Scope:
        return scope_for(getattr(request.state, "device_identity", None),
                         auth_required=bool(_api_token))

    def _unknown_session() -> JSONResponse:
        return JSONResponse(status_code=404, content={"error": "unknown session"})

    class _SessionNotYours(Exception):
        """Raised by the path guard; answered with the same 404 as a missing session."""

    @app.exception_handler(_SessionNotYours)
    async def _answer_session_not_yours(request: Request, exc: _SessionNotYours) -> JSONResponse:
        return _unknown_session()

    async def _guard_session_path(request: Request) -> None:
        sid = request.path_params.get("session_id")
        if sid is None:
            return
        # A read never creates anything. A write may bring a brand-new id into
        # existence (a client that mints its own id and configures it before its
        # first message) — admit() claims it for the device, on the same terms as
        # a first send. Everything else is the owner's or the operator's.
        reads = request.method in ("GET", "HEAD", "OPTIONS")
        scope = _scope(request)
        if not (_access.owns(scope, sid) if reads else _access.admit(scope, sid)):
            raise _SessionNotYours()

    # Must be appended BEFORE the first route is registered: add_api_route copies
    # the router's dependencies at the moment each route is created.
    app.router.dependencies.append(Depends(_guard_session_path))

    # ── Bearer token auth + body-size guard on /api/* routes ────────

    _MAX_BODY_BYTES = 2 * 1024 * 1024  # REST bodies are JSON/text; file uploads use the WS, not /api
    # Exception to the WS-upload rule: the live recorder's multipart trace
    # upload (events JSON + JPEG screenshots) comes from the browser
    # extension, which has no WS client. Capped separately.
    _MAX_RECORDING_BODY_BYTES = 32 * 1024 * 1024
    _RECORDING_UPLOAD_PATH = "/api/learning/live-upload"
    _VIDEO_INGEST_UPLOAD_PATH = "/api/learning/video-ingest/upload"

    def _refuse_browser(request: Request) -> JSONResponse | None:
        """A 400 for a request from a web page (it carries an Origin), as /api/restart does; None otherwise.

        For the routes a page must never drive, whatever credential or none it carries: a form POST with no body
        is a "simple" request, so the browser sends it without a preflight and the CORS layer never sees it.
        """
        if request.headers.get("origin") is None:
            return None
        return JSONResponse(status_code=400, content={
            "error": "browser_not_allowed",
            "detail": "this is the owner's to do from an app, not from a web page (the request carried an "
                      "Origin header)"})
    # A chat project's reference file (PUT /api/chat-projects/{id}/files/{name}): up to 20 MB, read by the route with a
    # running count, so a chunked body is cut off too. Exactly that route shape, PUT only.
    _MAX_PROJECT_FILE_BYTES = 20 * 1024 * 1024
    import re as _re
    _PROJECT_FILE_PATH = _re.compile(r"^/api/chat-projects/[^/]+/files/[^/]+$")
    # A skill draft's accept or reject: the owner's to do from an app, never from a web page.
    _DRAFT_DECISION_PATH = _re.compile(r"^/api/learning/skill-drafts/.+/(?:accept|reject)$")

    @app.middleware("http")
    async def _check_bearer_token(request: Request, call_next):
        # Every decision here keys on the ROUTED path (the path the router
        # dispatches on), never on request.url. request.url is rebuilt from
        # the Host header, and on starlette <1.0.1 (CVE-2026-48710) a Host
        # like `x/abc?` moved the path boundary: request.url.path read "/abc"
        # while the router still ran /api/..., so this gate let the request
        # through with no token. The starlette floor fixes the rebuild; this
        # makes the gate not depend on it. tests/test_auth_uses_routed_path.py.
        path = _routed_path(request.scope)
        # Reject oversized bodies up front (by Content-Length, before any read).
        # NOTE: a chunked request without Content-Length sidesteps this — a hard
        # streaming cap belongs at the uvicorn/reverse-proxy layer.
        cl = request.headers.get("content-length")
        if cl is not None:
            body_cap = (
                _MAX_RECORDING_BODY_BYTES
                if path == _RECORDING_UPLOAD_PATH
                else _MAX_VIDEO_UPLOAD_BODY_BYTES
                if path == _VIDEO_INGEST_UPLOAD_PATH
                else _MAX_PROJECT_FILE_BYTES
                if request.method == "PUT" and _PROJECT_FILE_PATH.match(path)
                else _MAX_BODY_BYTES
            )
            try:
                if int(cl) > body_cap:
                    return JSONResponse(status_code=413, content={"error": "request body too large",
                                                                  "kind": "too_large"})
            except ValueError:
                return JSONResponse(status_code=400, content={"error": "invalid Content-Length"})
        # The EXACT list of routes that answer without a token (web/public_routes.py); each does its own
        # checks, because this gate no longer does. A request from a browser (an Origin header) is refused
        # first: these routes are for apps on this machine, never for a web page. The refusal is returned
        # from here, which wraps the CORS layer, so it carries no CORS headers.
        if is_public_route(request.method, path):
            if request.headers.get("origin"):
                return JSONResponse(status_code=400, content={
                    "error": "browser_not_allowed",
                    "detail": "this route is for the app on this Mac, not for a web page"})
            return await call_next(request)
        # CORS preflight (OPTIONS with Origin + Access-Control-Request-Method): browsers never attach
        # Authorization to preflights, so forward directly to CORSMiddleware (which short-circuits and
        # never invokes a route handler; it answers only origins web.cors allows for this path) — except
        # for the routes a web page may never drive, which must never answer a preflight with
        # Access-Control-* headers: public routes, POST /api/restart, a draft's accept/reject, and the
        # recording upload from anything but a registered extension.
        if (
            request.method == "OPTIONS"
            and request.headers.get("origin") is not None
            and request.headers.get("access-control-request-method", "").strip()
        ):
            pre_origin = request.headers.get("origin") or ""
            req_method = request.headers.get("access-control-request-method", "").strip().upper()
            effective = "GET" if req_method == "HEAD" else req_method
            # The same route under another spelling (a trailing or doubled slash) is refused the same way.
            same = _re.sub(r"/{2,}", "/", path)
            if len(same) > 1 and same.endswith("/"):
                same = same[:-1]
            if (
                is_public_route(effective, path)
                or (req_method == "POST" and same in ("/api/restart", _VIDEO_INGEST_UPLOAD_PATH))
                or _DRAFT_DECISION_PATH.match(same) is not None
                or (same == _RECORDING_UPLOAD_PATH
                    and not (pre_origin.startswith("chrome-extension://")
                             and _cors_policy.allows(pre_origin, _RECORDING_UPLOAD_PATH)))
            ):
                return JSONResponse(status_code=400, content={
                    "error": "browser_not_allowed",
                    "detail": "this route is for the app on this Mac, not for a web page"})
            return await call_next(request)
        # Loopback-port browser origins admitted ONLY via web.cors.allow_loopback_ports (not explicitly listed
        # in web.cors.allowed_origins and not own_ui_origin): strictly narrowed to authenticated SCOPED DEVICE
        # tokens on permitted scoped routes (never /acp, approvals, uploads, OPERATOR_ONLY,
        # MARKED_DEVICE_ALLOWED, or auth-off).
        req_origin = request.headers.get("origin")
        loopback_only_origin = (
            req_origin is not None
            and _cors_policy.is_loopback_only(req_origin, local_ip=scope_local_ip(request.scope))
        )
        request.state.loopback_only_origin = loopback_only_origin
        if loopback_only_origin:
            # Fail-closed when daemon auth is disabled: there is no scoped device identity to verify.
            if not _api_token:
                return JSONResponse(status_code=403, content={
                    "error": "loopback_origin_scoped_device_only",
                    "detail": "loopback-port browser origins require an authenticated scoped device token; "
                              "daemon auth is disabled"})
            # Non-/api, non-/v1 paths (e.g. /acp, /health, /) never run bearer auth and are never permitted
            # via allow_loopback_ports.
            if not path.startswith(("/api/", "/v1/")):
                return JSONResponse(status_code=403, content={
                    "error": "loopback_origin_route_refused",
                    "detail": "this route is not allowed from a loopback-port browser origin"})
        # /v1 is the OpenAI-compatible surface (web/openai_api.py): same
        # bearer, same device tokens. A route prefix outside this tuple is
        # an UNAUTHENTICATED route — widen here, never elsewhere.
        if _api_token and path.startswith(("/api/", "/v1/")):
            # GRAFT-MOBILE-BRIDGE 1: the bearer may be the global token or an
            # enrolled device token. verify_token compares constant-time (the
            # old `!=` here was the timing side-channel the graft spec flags)
            # and resolves who presented it; routes that care (POST
            # /api/devices is global-only, GET marks is_self) read the
            # identity off request.state.
            from prometheus.config.api_token import verify_token as _verify_token

            auth = request.headers.get("authorization", "")
            presented = auth[7:] if auth.startswith("Bearer ") else ""
            if loopback_only_origin and not presented:
                return JSONResponse(status_code=403, content={
                    "error": "loopback_origin_scoped_device_only",
                    "detail": "loopback-port browser origins require an authenticated scoped device token"})
            identity = _verify_token(presented, _api_token, _devices())
            if identity is None:
                return JSONResponse(status_code=401, content={"error": "unauthorized — set Authorization: Bearer <token>"})
            request.state.device_identity = identity
            # ACP devices are bound strictly to /acp (mirrors ws_server's bridge-path refusal):
            # never grant a platform="acp" credential any /api or /v1 REST route.
            _req_plat = str(identity.platform or "").strip().lower()
            if _req_plat == "acp":
                return JSONResponse(status_code=403, content={
                    "error": "acp_device_rest_refused",
                    "detail": "ACP devices may only connect to /acp; REST routes are refused"})
            # D22 limited scope: a Blackboard pillar credential may ONLY call the five
            # Blackboard action/read routes (never approvals, pairing, config, /api/code, /api/handoffs).
            if _req_plat.startswith("pillar:"):
                if loopback_only_origin:
                    return JSONResponse(status_code=403, content={
                        "error": "loopback_origin_scoped_device_only",
                        "detail": "loopback-port browser origins accept scoped device tokens only"})
                from prometheus.web.route_access import is_blackboard_pillar_allowed

                if _req_plat == "pillar:blackboard" and is_blackboard_pillar_allowed(request.method, path):
                    # Defense in depth: refuse any managed pillar token whose subprocess is no longer running.
                    _bb_launcher = getattr(app.state, "blackboard_pillar_launcher", None)
                    if (
                        _bb_launcher is not None
                        and getattr(_bb_launcher, "owns_pillar_id", lambda _pid: False)(identity.id)
                        and not getattr(_bb_launcher, "is_running", False)
                    ):
                        return JSONResponse(
                            status_code=401,
                            content={
                                "error": "pillar_not_running",
                                "detail": "Managed Blackboard pillar subprocess is no longer running",
                            },
                        )
                    return await call_next(request)
                return JSONResponse(status_code=403, content={
                    "error": "pillar_scope_refused",
                    "detail": "Pillar credentials are restricted to their D22 scoped routes"})
            # Loopback-port browser origins (admitted ONLY via web.cors.allow_loopback_ports):
            # require an enrolled scoped device token (NEVER main/global API key, owner device, upload-only or
            # studio-only)
            # AND enforce route exclusions server-side (defense-in-depth for simple CORS requests without preflight).
            if loopback_only_origin:
                if identity.is_operator or identity.upload_only or identity.studio_only:
                    return JSONResponse(status_code=403, content={
                        "error": "loopback_origin_scoped_device_only",
                        "detail": "loopback-port browser origins accept scoped device tokens only "
                                  "(master API key, owner device, upload-only and studio-only credentials "
                                  "are refused)"})
                if not _cors_policy.allows_loopback_route(request.method, path):
                    return JSONResponse(status_code=403, content={
                        "error": "loopback_origin_route_refused",
                        "detail": "this route is not allowed from a loopback-port browser origin"})
            # DEFAULT-DENY for a scoped device (web/route_access.py): the global token and an owner device are
            # the operator, and everyone else holds a token that may use only what that module lists. 403, not
            # 401: the token is valid, and a client that read 401 as "my token died" would sign itself out.
            # An UPLOAD-ONLY device (the browser extension's credential) gets exactly one door and not even the
            # chat client's list: a token that can only upload cannot be turned into a chat session.
            # A STUDIO-ONLY device (OAra Studio's credential) likewise gets only its own list: media generation.
            if identity.upload_only:
                if not is_upload_only_allowed(request.method, path):
                    return JSONResponse(status_code=403, content={
                        "error": "upload_only",
                        "detail": "this credential may upload a recording and do nothing else"})
            elif identity.studio_only:
                if not is_studio_only_allowed(request.method, path):
                    return JSONResponse(status_code=403, content={
                        "error": "studio_only",
                        "detail": "this credential may generate media for OAra Studio "
                                  "and do nothing else"})
            elif not identity.is_operator and not is_scoped_allowed(
                    request.method, path,
                    marked=lambda: bool(_devices_or_create().computer_allowed(identity.id))):
                return JSONResponse(status_code=403, content={
                    "error": "operator_only",
                    "detail": "this device may chat and manage its own sessions and device; "
                              "everything else belongs to the owner (the master token or an owner device)"})
        return await call_next(request)

    # ── /api/pair/local — same-Mac pairing with the one-time file secret ─────
    #
    # The one route that answers without a bearer (web/public_routes.py). It exists only on the app install
    # (PROMETHEUS_INSTALL_KIND=app), where Beacon on the SAME Mac has no other way to get a credential after
    # a reinstall: the secret is written by `Prometheus --pair` into a file only this user can read. It
    # requires a loopback peer AND a loopback Host header (DNS rebinding), refuses a browser (done by the
    # middleware above), compares the secret in constant time, and uses it exactly once. Wrong guesses never
    # lock anything: a 256-bit secret cannot be guessed, and a lockout here would only let another local
    # process stop the real client from pairing.
    @app.post("/api/pair/local")
    async def pair_local(request: Request):
        if not local_pairing.enabled():
            return JSONResponse(status_code=404, content={"error": "not_found"})
        if not (is_same_machine(request) and is_loopback_host_header(request.headers.get("host"))):
            logger.warning("Same-Mac pairing refused: the request did not come from this Mac")
            return JSONResponse(status_code=403, content={
                "error": "not_loopback",
                "detail": "this pairing secret is only accepted from this Mac, over localhost"})
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict) or not str(body.get("code") or "").strip():
            return JSONResponse(status_code=400, content={
                "error": "bad_request", "detail": 'expected a JSON body: {"code": "<secret>"}'})
        if not local_pairing.consume_if_matches(str(body["code"]).strip()):
            logger.warning("Same-Mac pairing attempt failed (wrong or already-used secret)")
            return JSONResponse(status_code=401, content={
                "error": "invalid_code", "detail": "wrong or already-used pairing secret"})
        web_cfg = config.get("web") or {}
        # The credential is a token for THIS device alone (an owner device in the shared registry), not the
        # daemon's API token; the client may name it, and nothing else in the body changes what is issued.
        issued = api_token_module.issue_owner_credential(
            config, devices=_devices_or_create(),
            name=_clean_device_name(body.get("name"), api_token_module.DEFAULT_OWNER_DEVICE_NAME))
        logger.info("Same-Mac pairing successful (secret consumed; credential value never logged)")
        # The ports this daemon is LISTENING on, read from its own sockets. The config says what was asked for at
        # start; it may have been edited since, or have asked for 0, and a client told the wrong port pairs and
        # then cannot connect. The config answers only when no listener can be asked (Starlette's test client).
        bridge = getattr(request.app.state, "ws_bridge", None)
        return {
            "token": issued.token,
            # Additive: how many earlier owner credentials of this Mac this pairing replaced.
            "revoked_previous": issued.revoked_previous,
            "api_base_port": bound_port(getattr(request.app.state, "http_server", None))
                             or int(web_cfg.get("api_port", 8005) or 8005),
            "ws_port": getattr(bridge, "bound_port", None) or int(web_cfg.get("ws_port", 8010) or 8010),
            # The node key to pin for the identity challenge, and the instance it belongs to (as /api/status).
            **identity_fields(),
        }

    def _clean_device_name(raw: Any, default: str) -> str:
        """A device name the person will read in a list: printable, trimmed, at most 64 characters."""
        text = "".join(ch for ch in str(raw or "") if ch.isprintable()).strip()
        return text[:64].strip() or default

    # ── /api/restart — the operator applies a saved setting (Beacon's v0.4 spec, 2.4) ─────
    #
    # PUT /api/network only saves; listeners are bound at start. This answers 202 and THEN asks the daemon to
    # restart (a background task, so the answer is sent first): its ordinary graceful shutdown, then a re-exec of
    # the same command line in the same process (daemon.reexec), so it comes back under launchd, systemd or a
    # terminal alike, with the same instance key and so the same hello fp. Operator only: the gate refuses a
    # scoped device (web/route_access.OPERATOR_ONLY). A process with no hook (not started as the daemon) says so.
    @app.post("/api/restart")
    async def restart_daemon(request: Request):
        # Never a web page's to ask for, whatever credential it carries: a browser shows itself by Origin.
        if request.headers.get("origin"):
            return JSONResponse(status_code=400, content={
                "error": "browser_not_allowed",
                "detail": "a restart is not accepted from a web page (the request carried an Origin header)"})
        request_restart = getattr(request.app.state, "request_restart", None)
        if request_restart is None:
            return JSONResponse(status_code=503, content={
                "error": "restart_unavailable",
                "detail": "this process cannot restart itself: it was not started as the daemon"})
        logger.info("Restart requested over the API")
        return JSONResponse(status_code=202, content={"restarting": True},
                            background=BackgroundTask(request_restart))

    # ── /api/devices — enrolment, listing, revocation (GRAFT 1) ─────

    @app.post("/api/devices", status_code=201)
    async def create_device(request: Request):
        identity = getattr(request.state, "device_identity", None)
        if _api_token and (identity is None or not identity.is_global):
            # Global-only BY DESIGN: a stolen phone must not be able to enrol
            # a second attacker device. 401, not 403 — a device token is the
            # wrong credential for this route, not a lesser one.
            return JSONResponse(status_code=401, content={
                "error": "minting a device token requires the global token"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be JSON"})
        name = str(body.get("name") or "").strip()
        if not name:
            return JSONResponse(status_code=400, content={"error": "name is required"})
        platform = registry_platform(body.get("platform"))
        owner = body.get("owner", False)
        if not isinstance(owner, bool):
            return JSONResponse(status_code=400, content={"error": "owner must be true or false"})
        upload_only = body.get("upload_only", False)
        if not isinstance(upload_only, bool):
            return JSONResponse(status_code=400, content={"error": "upload_only must be true or false"})
        studio_only = body.get("studio_only", False)
        if not isinstance(studio_only, bool):
            return JSONResponse(status_code=400, content={"error": "studio_only must be true or false"})
        if studio_only:
            # OAra Studio's credential: media generation and nothing else, so Studio never holds the
            # owner token. Its media spend is held to web.studio_device.daily_cap_usd.
            if owner or upload_only:
                return JSONResponse(status_code=400, content={
                    "error": "a studio_only device is never also owner or upload_only"})
            return _devices_or_create().mint_studio(name)
        if upload_only:
            # The browser extension's credential: it may upload a recording and nothing else, so the extension
            # never holds the owner token. Registered with the extension's id, which is also the one extension
            # origin the CORS layer allows for it.
            if owner:
                return JSONResponse(status_code=400, content={
                    "error": "a device is owner or upload_only, never both"})
            try:
                return _devices_or_create().mint_uploader(name, str(body.get("extension_id") or ""))
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": str(exc)})
        # The response is the ONLY copy of the plaintext token that will ever
        # exist — the store keeps a SHA-256.
        if owner:
            # The global token minting an OWNER device — the person's own cockpit on THIS Mac trading the
            # setup-mode token for one of its own. This route issues owner tokens for THIS Mac only (Will,
            # 2026-10-08): from any other address it is refused, and the other computer is enrolled as an
            # ordinary, scoped device, or becomes an owner device only through a one-time code the person
            # mints on this machine (`oara pair --owner`, web/owner_code_routes.py). From this Mac's loopback
            # address it carries the same-Mac source and replaces the earlier same-Mac credentials, exactly as a
            # re-pairing does.
            # (The test is `is_same_machine`: a loopback TCP peer AND no relay header (X-Forwarded-For, Forwarded,
            # X-Real-IP, Via, ...). A proxy on this machine (`tailscale serve`, cloudflared, nginx) connects from
            # loopback and relays requests from anywhere; a header it adds gives it away, and one that adds none
            # (nginx's bare proxy_pass, a TCP forwarder) is not seen by any peer test.)
            if not is_same_machine(request):
                return JSONResponse(status_code=403, content={
                    "error": "owner devices are issued only for this Mac, from this Mac; enrol another "
                             "computer without owner (an ordinary, scoped device), or make it an owner device "
                             "with a code from `oara pair --owner` run on this machine"})
            minted = _devices_or_create().mint_owner(
                name, platform, by=api_token_module.OWNER_SOURCE_SAME_MAC_MINT,
                replaces=api_token_module.SAME_MAC_OWNER_SOURCES)
            minted["revoked_previous"] = len(minted["revoked_previous"])
            return minted
        return _devices_or_create().mint(name, platform)

    @app.get("/api/devices")
    async def list_devices(request: Request):
        identity = getattr(request.state, "device_identity", None)
        self_id = identity.id if identity is not None else ""
        _store = _devices_or_create()
        _marked = _store.computer_device_ids()
        _owners = _store.owner_sources(include_revoked=True)  # a tombstone keeps its history
        _held = _store.device_profiles()
        _uploaders = _store.uploader_devices()
        _studios = _store.studio_device_ids()
        # An operator (the global token or an owner device) sees every device. A SCOPED device sees itself:
        # a client still finds its own row (is_self, its id, its push state), and learns nothing about who
        # else is enrolled (names, platforms, last seen, the owner flag), which an approved device is
        # otherwise handed. With auth off everyone is the operator.
        _everyone = not _api_token or (identity is not None and identity.is_operator)
        return [{
            "id": d.id, "name": d.name, "platform": d.platform,
            "created_at": d.created_at, "last_seen_at": d.last_seen_at,
            # #348. last_seen_at is the DEVICE reaching us; these are us reaching the DEVICE.
            # A phone can be seen every minute and have received nothing for a week, and before
            # this there was no way to tell that from a working push path.
            "last_push_at": d.last_push_at, "last_push_status": d.last_push_status,
            "revoked_at": d.revoked_at, "is_self": d.id == self_id,
            # Computer use v1.1 (W3): a PERSON marked this device. Only a
            # marked device may start a desktop task or answer its prompts.
            "computer": d.id in _marked,
            # P2: the person's OWN device (operator-equivalent for sessions and devices, not root),
            # and the route that issued it ("same-mac-pairing", "global-token"), so a standing owner
            # credential is visible and revocable rather than something nobody can see.
            "owner": d.id in _owners,
            "owner_source": _owners.get(d.id),
            # The profile the operator holds this device to (every run under its sessions), or None.
            "profile": _held.get(d.id),
            # The browser extension's credential: it may upload a recording and nothing else.
            "upload_only": d.id in _uploaders,
            "extension_id": _uploaders.get(d.id),
            # OAra Studio's credential: media generation, metered, and nothing else.
            "studio_only": d.id in _studios,
        } for d in _store.list_devices() if _everyone or d.id == self_id]

    def _may_manage_push(request: Request, device_id: str):
        """Push/activity registration is the device's own business (or the
        global operator's): device A must not re-point device B's pushes.
        Returns an error response, or None when allowed."""
        identity = getattr(request.state, "device_identity", None)
        if _api_token and not (identity is not None and
                               (identity.is_global or identity.id == device_id)):
            return JSONResponse(status_code=401, content={
                "error": "a device may only manage its own push registration"})
        return None

    @app.put("/api/devices/{device_id}/push")
    async def register_push(device_id: str, request: Request):
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be JSON"})
        apns_token = str(body.get("apns_token") or "").strip()
        environment = str(body.get("environment") or "").strip()
        bundle_id = str(body.get("bundle_id") or "").strip()
        if not apns_token or environment not in ("sandbox", "production") or not bundle_id:
            return JSONResponse(status_code=400, content={
                "error": "need apns_token, environment (sandbox|production), bundle_id"})
        if not _devices_or_create().set_push(device_id, apns_token, environment, bundle_id):
            return JSONResponse(status_code=404, content={"error": f"unknown or revoked device {device_id}"})
        return {"ok": True}

    @app.delete("/api/devices/{device_id}/push")
    async def unregister_push(device_id: str, request: Request):
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        if not _devices_or_create().clear_push(device_id):
            return JSONResponse(status_code=404, content={"error": f"unknown device {device_id}"})
        return {"ok": True}

    #: A push-to-start or activity token is a short hex string; anything far longer is not one.
    _ACTIVITY_TOKEN_CAP = 512

    def _activity_key(body: dict):
        """``(kind, id)`` from an activity body, or an error response.

        ``{kind, id}`` with kind ``turn | task | coding | desktop`` (Piece 18), or the older ``{session_id}``, which
        keeps meaning ``kind: turn``. A turn is keyed by its session id and stored apart from every other kind, so
        session ``coding:c1`` and coding run ``c1`` never share a token."""
        from prometheus.push.job_activity import ID_CAP, JOB_KINDS

        if "kind" in body or "id" in body:
            kind = str(body.get("kind") or "").strip()
            job_id = str(body.get("id") or "").strip()
            if kind not in JOB_KINDS or not job_id:
                return JSONResponse(status_code=400, content={
                    "error": f"need kind ({' | '.join(JOB_KINDS)}) and id"})
        else:
            kind, job_id = "turn", str(body.get("session_id") or "").strip()
            if not job_id:
                return JSONResponse(status_code=400, content={"error": "need session_id, or kind and id"})
        if len(job_id) > ID_CAP:
            return JSONResponse(status_code=400, content={"error": f"id longer than {ID_CAP} characters"})
        return kind, job_id

    def _may_follow(request: Request, kind: str, job_id: str):
        """A live activity streams a job's progress to the phone. A turn: for a session the device owns (an
        operator, any; not-yours is the 404 a missing session gets). Every other kind is the operator's: a scoped
        device sees no task, coding run or desktop task anywhere else either."""
        if kind == "turn":
            return None if _access.owns(_scope(request), job_id) else _unknown_session()
        if not _scope(request).unrestricted:
            return JSONResponse(status_code=403, content={"error": "operator_only"})
        return None

    @app.post("/api/devices/{device_id}/activity")
    async def register_activity(device_id: str, request: Request):
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be JSON"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        key = _activity_key(body)
        if isinstance(key, JSONResponse):
            return key
        kind, job_id = key
        activity_token = str(body.get("activity_token") or "").strip()
        if not activity_token or len(activity_token) > _ACTIVITY_TOKEN_CAP:
            return JSONResponse(status_code=400, content={"error": "need activity_token"})
        if (err := _may_follow(request, kind, job_id)) is not None:
            return err
        # A token for a job that ended before the phone registered it (the end went to nobody) is answered with the
        # end at once and not stored (push/job_activity.py, end_if_ended).
        watcher = getattr(app.state, "job_activity_watcher", None)
        if watcher is not None and await watcher.end_if_ended(device_id, kind, job_id, activity_token):
            return {"ok": True, "ended": True}
        if kind == "turn":
            _devices_or_create().set_activity_token(device_id, job_id, activity_token)
        else:
            _devices_or_create().set_job_activity_token(device_id, kind, job_id, activity_token)
        return {"ok": True}

    @app.delete("/api/devices/{device_id}/activity")
    async def unregister_activity(device_id: str, request: Request):
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            body = {}
        key = _activity_key(body if isinstance(body, dict) else {})
        if isinstance(key, JSONResponse):
            return key
        kind, job_id = key
        if kind == "turn":
            _devices_or_create().clear_activity_token(device_id, job_id)
        else:
            _devices_or_create().clear_job_activity_token(device_id, kind, job_id)
        return {"ok": True}

    @app.put("/api/devices/{device_id}/activity-start")
    async def register_activity_start(device_id: str, request: Request):
        """A phone's push-to-start token (iOS 17.2), so the daemon can start a Live Activity on it for a job it did
        not start (push/job_activity.py). Body ``{"token": str}``. The device's own registration, like ``/push``.
        Never listed by ``GET /api/devices``."""
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be JSON"})
        token = str((body if isinstance(body, dict) else {}).get("token") or "").strip()
        if not token or len(token) > _ACTIVITY_TOKEN_CAP:
            return JSONResponse(status_code=400, content={"error": "need token"})
        if not _devices_or_create().set_activity_start_token(device_id, token):
            return JSONResponse(status_code=404, content={"error": f"unknown or revoked device {device_id}"})
        return {"ok": True}

    @app.delete("/api/devices/{device_id}/activity-start")
    async def unregister_activity_start(device_id: str, request: Request):
        if (err := _may_manage_push(request, device_id)) is not None:
            return err
        if not _devices_or_create().clear_activity_start_token(device_id):
            return JSONResponse(status_code=404, content={"error": f"unknown device {device_id}"})
        return {"ok": True}

    @app.delete("/api/devices/{device_id}")
    async def revoke_device(device_id: str, request: Request):
        # A device revokes ITSELF (a phone on "Sign out"); the global token and an
        # OWNER device (the person's own — operator-equivalent) revoke any device.
        # A device naming another is refused BEFORE the
        # lookup, so an unknown id and somebody else's get the same answer.
        # 403, not 401: the token is valid — it is the target that is not its
        # to revoke, and a client that read 401 as "my token died" would
        # sign itself out. Revocation is a tombstone; the next request or WS
        # connect with that device's token fails auth.
        _who = _scope(request)
        if not _who.unrestricted and _who.device_id != device_id:
            return JSONResponse(status_code=403, content={
                "error": "a device may only revoke itself"})
        if not _devices_or_create().revoke(device_id):
            return JSONResponse(status_code=404, content={"error": f"unknown device {device_id}"})
        return {"ok": True, "id": device_id}

    @app.put("/api/devices/{device_id}/profile")
    async def hold_device_to_profile(device_id: str, request: Request):
        """Hold a device to a profile, or lift its hold. Body: ``{"profile": str}``; null or blank lifts it.

        Every run under one of the device's sessions is then held to that profile: offered only its tools,
        refused any other at the call, with no fallback that widens it. For a caller beside the owner's own
        assistant that must stay read-only. The operator's (the middleware refuses a scoped device), and an owner
        device cannot be held: it is the operator, and could lift it.

        Setting a hold on a device with none applies at once. Lifting or changing one answers 202 with a pending
        request: a consent prompt only a person can approve (the Telegram owner, or a Beacon device a person
        marked), never the API token. The hold stands until then.
        """
        from prometheus.permissions import approver as _approver

        if not _scope(request).unrestricted:
            return JSONResponse(status_code=403, content={"error": "operator_only"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        raw = body.get("profile") if isinstance(body, dict) else None
        if raw is not None and not isinstance(raw, str):
            return JSONResponse(status_code=400, content={"error": "profile must be a string or null"})
        name = (raw or "").strip()
        store = _devices_or_create()
        device = next((d for d in store.list_devices() if d.id == device_id and d.revoked_at is None), None)
        if device is None:
            return JSONResponse(status_code=404, content={"error": f"unknown device {device_id}"})
        if name:
            if store.is_owner(device_id):
                return JSONResponse(status_code=400, content={
                    "error": "an owner device cannot be held to a profile: it is the operator, and could lift "
                             "the hold itself. Hold a scoped device instead."})
            if profile_state is None:
                return JSONResponse(status_code=503, content={"error": "profile store unavailable"})
            if profile_state._store.get(name) is None:
                return JSONResponse(status_code=400, content={
                    "error": f"unknown profile {name!r}", "known": profile_state._store.names()})
        current = store.device_profile(device_id)
        if current and (name or None) != current:
            # LIFTING or CHANGING a hold widens what the device may run, and no credential this route can see
            # proves a person: the API token sits where a model's shell can read it. So it asks the owner, on the
            # approval surfaces, and the hold stands until a person approves (permissions/hold_lifts.py).
            channel = app.state.hold_lifts
            if getattr(channel.people, "devices", None) is None:
                channel.people.bind_device_store(store)
            request_id = channel.request_lift(device_id, device.name, current=current, to=name or None,
                                              by=_approver.from_request(request))
            return JSONResponse(status_code=202, content={
                "id": device_id, "profile": current,
                "pending": {"request_id": request_id, "to": name or None,
                            "detail": "The hold stands until the owner approves this from Telegram or Beacon."}})
        if current == (name or None):
            return {"id": device_id, "profile": current}
        if not store.set_profile(device_id, name or None, by=_approver.from_request(request).label):
            return JSONResponse(status_code=404, content={"error": f"unknown device {device_id}"})
        return {"id": device_id, "profile": name or None}

    # Store references for route handlers
    app.state.config = config
    app.state.signal_bus = signal_bus
    app.state.session_mgr = session_mgr
    app.state.telemetry = telemetry
    app.state.skill_registry = skill_registry
    app.state.profile_store = profile_store
    # ActiveProfileState — the SAME holder the loop constructions resolve
    # through. When present it is the single source of truth; the bare
    # app.state.active_profile string below is only the fallback for
    # profile_state-less embeddings (tests, standalone create_app).
    app.state.profile_state = profile_state
    app.state.lcm_engine = lcm_engine
    app.state.agent_loop = agent_loop
    app.state.approval_queue = approval_queue
    app.state.model_router = model_router  # Sprint B / Piece 1: REST exposes its per-session overrides
    app.state.skill_creator = skill_creator  # live recorder: THE write path for auto-skills
    app.state.start_time = _start_time
    app.state.boot_sha = boot_sha
    app.state.agent_state = "idle"
    app.state.current_model = config.get("model", {}).get("model", "unknown")
    app.state.current_provider = config.get("model", {}).get("provider", "unknown")

    # ── Resolved context window ─────────────────────────────────────
    # create_app() had NO budget in scope, so the one route that needed a
    # context window typed the old default: /api/lcm reported "limit": 24000
    # on a daemon whose config said 72000 and whose llama.cpp server reported
    # 32768. It also PASSED that literal to assemble(), so the panel's
    # total_tokens / fresh_count / summary_count / compression_ratio all
    # described a window that does not exist rather than a stale view of the
    # real one.
    #
    # daemon.py:660 documents the identical failure on the agent-loop path
    # ("a config effective_limit that outlived a model swap silently won").
    # This is that fix, applied to the web layer — through the SAME resolver,
    # not a second copy of the rules.
    app.state.detected_context_size = detected_context_size
    app.state.local_model = local_model
    app.state.detected_kv_cache = detected_kv_cache
    # The backend registry (providers/backends.py): the one table of local
    # inference boxes and what each is serving. /api/backends probes it,
    # /api/status renders its cache. None on a bare create_app() — the routes
    # then say so rather than inventing an empty fleet.
    app.state.backend_registry = backend_registry
    # The desktop driver as an Integration (computer/integration.py): health
    # known before dispatch, nothing constructed while it is off. Its target
    # registry is the one /api/status reports — None while disabled, which is
    # distinguishable from "declared, nothing bound".
    app.state.computer_integration = computer_integration
    app.state.computer_targets = getattr(computer_integration, "targets", None)
    # The door (computer-use v1.1 PR 5): the task runner, or None while
    # computer use is off — then every door route answers 404 and the
    # approval surface is exactly the queue it was before.
    app.state.computer_runner = computer_runner
    if computer_runner is not None:
        from prometheus.permissions.approval_queue import ApprovalQueues

        _channel = getattr(computer_runner, "channel", None)
        _current = app.state.approval_queue
        if _channel is not None and not (
            isinstance(_current, ApprovalQueues) and _channel in _current.queues
        ):
            app.state.approval_queue = ApprovalQueues(_current, _channel)

    # Lifting a device's hold asks a person (permissions/hold_lifts.py): a consent prompt beside tool and desktop
    # prompts, on the same approval surface. The daemon passes its channel (its gate, Telegram, signal bus); a
    # bare app builds one, which still asks and still refuses every credential but a person's.
    if hold_lifts is None:
        from prometheus.computer.door import PersonCheck
        from prometheus.config.shipped_defaults import resolve_owner_chat_id, resolve_telegram_owner_ids
        from prometheus.permissions.hold_lifts import HoldLiftChannel

        _gateway_cfg = (config or {}).get("gateway")
        hold_lifts = HoldLiftChannel(
            people=PersonCheck(device_store=_devices(),
                               telegram_user_ids=resolve_telegram_owner_ids(_gateway_cfg)),
            devices=_devices_or_create,
            security_gate=getattr(app.state.approval_queue, "_security_gate", None),
            owner_chat_id=resolve_owner_chat_id(_gateway_cfg),
        )
    app.state.hold_lifts = hold_lifts
    from prometheus.permissions.approval_queue import ApprovalQueues as _Queues

    _surface = app.state.approval_queue
    if not (isinstance(_surface, _Queues) and hold_lifts in _surface.queues):
        app.state.approval_queue = _Queues(_surface, hold_lifts)

    def _resolved_context_limit(
        model: str | None = None,
        backend: str | None = None,
    ) -> tuple[int | None, str]:
        """(limit, source) for *model*, defaulting to the serving model.

        Read off app.state rather than the closure so a late re-wire (the
        identity probe swapping the served model) is picked up on the next
        request instead of being frozen at construction.
        """
        from prometheus.context.budget import resolve_effective_limit

        try:
            reg = _registry()
            spec = reg.get(backend) if (reg is not None and backend) else None
            return resolve_effective_limit(
                config.get("context") or {},
                model=model or getattr(app.state, "current_model", None),
                local_model=getattr(app.state, "local_model", None),
                detected_limit=getattr(app.state, "detected_context_size", None),
                # Multi-backend: the registry's live windows, keyed by backend,
                # and the operator hint for a box the probe could not size.
                backend=backend,
                detected=reg.detected_windows() if (reg is not None and backend) else None,
                backend_hint=getattr(spec, "context_limit", None),
            )
        except Exception:
            import logging

            logging.getLogger(__name__).exception(
                "context limit resolution failed — reporting unknown"
            )
            return None, "unknown"

    def _skill_loads_block() -> dict[str, Any]:
        """Loads per skill, most-loaded first: the status view of the skill-load counter."""
        tel = getattr(app.state, "telemetry", None)
        if tel is None or not hasattr(tel, "skill_load_stats"):
            return {"available": False}
        stats = tel.skill_load_stats()
        skills = sorted(
            ({"name": name, "source": s.get("source"), "loads": s["loads"],
              "last_loaded_at": s["last_loaded_at"]} for name, s in stats.items()),
            key=lambda s: (-s["loads"], s["name"]),
        )
        return {"total": sum(s["loads"] for s in skills), "skills": skills}

    def _context_block() -> dict[str, Any]:
        """The budget in force, plus the inputs that produced it.

        All three numbers in one place, deliberately: the incident that
        motivated this was three disagreeing values (config 72000, server
        32768, panel 24000) with no surface that showed them together.
        """
        from prometheus.context.budget import FALLBACK_SOURCES
        from prometheus.context.window_report import last_report

        limit, source = _resolved_context_limit()
        return {
            "limit": limit,
            "source": source,
            # True when nothing measured or declared this window (a config
            # global, the cloud default, or nothing): a client can say so.
            "fallback": source in FALLBACK_SOURCES,
            # context.model_overrides keys no served model matches (logged as
            # a WARNING at boot): entries that are never applied.
            "unmatched_overrides": last_report().get("unmatched_overrides", []),
            # None = detection never ran or the backend was unreachable. The
            # budget then comes from config, which is a HINT: correct only
            # until the served model changes underneath it.
            "detected_n_ctx": getattr(app.state, "detected_context_size", None),
            "local_model": getattr(app.state, "local_model", None),
            "configured_limit": (config.get("context") or {}).get(
                "effective_limit"
            ),
            # The server's K/V cache quantisation — RECORDED, not governed.
            # Prometheus does not launch llama-server, so there is deliberately
            # no config key for this; a key here would misdescribe what the
            # harness controls. None = never probed; a dict with
            # source="unreported" = the server was asked and has no such
            # field, which is different from "we did not look" and different
            # again from a confirmed f16.
            "kv_cache": getattr(app.state, "detected_kv_cache", None),
        }
    app.state.active_profile = (
        profile_state.name if profile_state is not None
        else config.get("profiles", {}).get("default", "full")
    )

    # Coding live-stream (feat/coding-livestream): tails telemetry.db per coding
    # run and fans coding_round/coding_complete/coding_stream_error over the WS
    # bridge. Read-only; started by POST /api/code, stopped by the run's
    # task_completed/task_failed event (subscribed here).
    # With telemetry off there is no stream: the coding subprocess reads the
    # same key and writes no rows, and the tail's connect would CREATE
    # telemetry.db. POST /api/code already handles a missing stream.
    from prometheus.coding.livestream import CodingLiveStream, DEFAULT_DB_PATH
    from prometheus.telemetry.tracker import telemetry_is_off
    coding_stream: CodingLiveStream | None = None
    if not telemetry_is_off():
        coding_stream = CodingLiveStream(
            signal_bus,
            db_path=getattr(telemetry, "db_path", DEFAULT_DB_PATH),
        )
        coding_stream.subscribe_lifecycle()
    app.state.coding_stream = coding_stream

    # Run-level events (hooks/1.1, D17) — off by default. Wired HERE, beside
    # the coding live-stream that reads the same terminal task signals, so it
    # does not depend on SENTINEL being enabled. With the key absent or false
    # nothing is subscribed; with it true, terminal coding-run signals become
    # run_finished / run_failed for whatever hooks subscribe (observe-only).
    try:
        from prometheus.hooks.run_events import RunEventEmitter, run_events_enabled

        if run_events_enabled(config) and signal_bus is not None:
            _hook_exec = getattr(agent_loop, "_hook_executor", None) if agent_loop else None
            if _hook_exec is not None:
                _run_emitter = RunEventEmitter(_hook_exec)
                _run_emitter.subscribe(signal_bus)
                app.state.run_event_emitter = _run_emitter
                logger.info("Run-level events enabled (hooks/1.1, observe-only)")
            else:
                logger.warning("blackboard.run_events.enabled but no hook executor — run events not wired")
    except Exception:
        logger.warning("Run-event wiring failed", exc_info=True)

    # ── Boot-SHA staleness (merged-but-dark detector) ───────────────
    # running_sha = repo HEAD captured at process boot (frozen on app.state);
    # tree_head = live repo HEAD now. They differ when new code is on disk that
    # this process hasn't loaded. "unknown" on either side → never stale.
    # Not a Prometheus checkout (Homebrew, pip, the Mac app) → both null: any
    # repository above the package is someone else's (environment.py).
    def _staleness() -> tuple[str | None, str | None, bool]:
        if is_source_checkout() is False:
            return None, None, False
        running = getattr(app.state, "boot_sha", "unknown")
        tree = git_head_sha()
        stale = running != "unknown" and tree != "unknown" and running != tree
        return running, tree, stale

    # ── Deployment freshness (the SECOND axis) ──────────────────────
    # `stale` above answers ONE question: is this process behind the tree it
    # booted from? It is structurally blind to the tree being behind
    # origin/main, which is how `stale: false` was reported on 2026-09-19
    # with two merged commits undeployed.
    #
    # `stale` KEEPS ITS MEANING. It is on the unauthenticated /health that
    # external monitors poll, and redefining it would move someone else's
    # alerting silently. The new axis ships beside it instead, with its own
    # vocabulary and — crucially — its own `unknown`.
    def _deployment() -> dict[str, Any]:
        # The fetcher's state is the operand the staleness gate rules on.
        # ⚠ Passing the STATE, never the fetcher: a status read must never be
        # able to trigger a fetch. `deployment_freshness` reads git locally
        # and reaches no network — pinned by
        # `test_the_status_route_never_fetches`.
        fetcher = getattr(app.state, "origin_fetcher", None)
        return deployment_freshness(
            getattr(app.state, "boot_sha", "unknown"),
            fetch_state=getattr(fetcher, "state", None),
        )

    # ── Hello (unauthenticated: a device with no address or token asks this first) ──
    # A public route (web/public_routes.py), so the bearer gate does not apply and the route does its own
    # checking: no browsers, a per-peer limit, no CORS, no disk writes. Contract: docs/PAIRING-APPROVAL-API.md.
    _hello_limiter = hello_mod.new_limiter()
    from prometheus.web.identity_challenge import identity_hosts as _identity_hosts_of

    _identity_hosts = _identity_hosts_of(config)

    def _hello_payload(tls: bool = False) -> dict[str, Any]:
        """*tls*: whether the port being described speaks TLS (the asked port for the route, the advertised
        port for mDNS)."""
        return hello_mod.build_hello(
            config, auth_on=bool(_api_token),
            approval=app.state.pairing.settings.requests_enabled, tls=tls)

    # ONE builder for the route and for the mDNS TXT record (web/discovery.py reads it from here), so what the
    # daemon announces on the network and what it answers over HTTP cannot drift.
    app.state.hello_payload = _hello_payload

    @app.get("/api/hello")
    async def hello(request: Request):
        # Per listener: the port this request came in on speaks TLS or it does not.
        tls = request.url.scheme == "https"
        return hello_mod.hello_response(request, _hello_limiter, lambda: _hello_payload(tls))

    # ── Identity challenge (unauthenticated: a paired client checks who it reached BEFORE sending its token) ──
    # web/identity_challenge.py. Hello's limiter and browser refusal; stateless, writes nothing.
    @app.post("/api/identity/challenge")
    async def identity_challenge(request: Request):
        from prometheus.web import identity_challenge as challenge_mod

        from prometheus.web.loopback import local_address

        tls = request.url.scheme == "https"
        try:
            body = await request.json()
        except Exception:  # noqa: BLE001 - no body or not JSON: the nonce check refuses it
            body = None
        # v2 (GHSA-75cg-fxc2-f93j) binds the host the client dialled: the Host header exactly as received (one of
        # them, never X-Forwarded-Host) and the local address the connection arrived on.
        hosts = [v for k, v in request.scope.get("headers") or () if k.lower() == b"host"]
        host_header = hosts[0].decode("latin-1") if len(hosts) == 1 else None
        return hello_mod.guarded_response(
            request, _hello_limiter,
            lambda: challenge_mod.answer(body, tls=tls, host_header=host_header, local_ip=local_address(request),
                                         extra_hosts=_identity_hosts))

    # ── Root ────────────────────────────────────────────────────────

    @app.get("/")
    async def root():
        return {
            "name": "Prometheus Mission Control",
            "version": package_version(),
            "endpoints": [
                "/api/status", "/api/sessions", "/api/telemetry",
                "/api/cron", "/api/approvals", "/api/chat",
                "/api/config", "/api/skills", "/api/profiles",
                "/api/wiki/stats", "/api/sentinel", "/api/events/recent",
                "/api/tools/deferred", "/api/tools/recent",
                "/api/files", "/api/documents", "/api/artifacts",
            ],
        }

    # ── Health (unauthenticated; for external monitors) ─────────────
    # Lives outside /api/ so the bearer-token middleware never blocks it.
    # Fixes the 404 flood from the host polling GET /health (audit #6).
    def _config_pins_summary() -> dict:
        """Counts only — safe for the unauthenticated /health."""
        from prometheus.daemon import CONFIG_PINS_STATE
        return {
            "active": len(CONFIG_PINS_STATE.get("pins") or {}),
            "drift_corrected_at_boot": len(CONFIG_PINS_STATE.get("drifted") or []),
        }

    def _config_pins_detail() -> dict:
        """Keys, values and boot outcome. Bearer-gated callers only."""
        from prometheus.daemon import CONFIG_PIN_EFFECT, CONFIG_PINS_STATE
        pins = CONFIG_PINS_STATE.get("pins") or {}
        drifted = CONFIG_PINS_STATE.get("drifted") or []
        return {
            "path": CONFIG_PINS_STATE.get("path"),
            "active": len(pins),
            "pins": dict(pins),
            "drift_corrected_at_boot": list(drifted),
            # The SAME sentence the boot WARNING logs. One mechanism, one
            # description, so a log-reader and a surface-reader agree.
            "effect": CONFIG_PIN_EFFECT,
        }

    @app.get("/health")
    async def health():
        return {
            "status": "ok",
            "service": "prometheus",
            "uptime_seconds": time.time() - app.state.start_time,
            # Bare staleness bool for external monitors — no SHA leaked on this
            # unauthenticated endpoint (full SHAs are on bearer-gated /api/status).
            "stale": _staleness()[2],
            # Rollup STRING, no SHAs — same reason `stale` leaks none here.
            # A monitor that only knows the bool still sees `stale`; one that
            # reads this also sees behind-origin, and sees `unknown` as its
            # own answer rather than as "fine".
            "deployment_state": _deployment()["state"],
            # config_pins: COUNTS ONLY. This endpoint is unauthenticated, and
            # the pinned values include a backend URL and model names — the
            # same reason no SHA is exposed here. Keys and values are on
            # bearer-gated /api/status. `active` answers "is anything pinned?",
            # which was the whole gap: a pin previously had no surface at all.
            "config_pins": _config_pins_summary(),
        }

    # ── Status ──────────────────────────────────────────────────────

    def _iteration_ceilings() -> dict[str, Any]:
        """Ceilings from the live web/Beacon LoopContext, or None if unwired.

        ``cloud`` is deliberately NOT coerced to an int. ``None`` there is a
        distinct, meaningful state: ``_effective_max_tool_iterations``
        (agent_loop.py:690-691) short-circuits when the cloud ceiling is None
        and returns the LOCAL value for every provider regardless of tier. So
        null means "cloud requests use the local ceiling", NOT "unset" or
        "unlimited" -- and reporting a tidy integer there would be a lie.

        There is no single "effective" number to report: the guard picks between
        these two per check, on ``adapter.tier == "off"``, because the adapter
        can swap mid-loop via _try_model_fallback. Hence two labelled values.

        ``max_turns`` is the separate ROUND cap (``model.max_turns``, #774): it
        counts model rounds, not tool calls, and whichever limit is reached
        first ends the turn.
        """
        bridge = getattr(app.state, "ws_bridge", None)
        ctx = getattr(bridge, "loop_context", None) if bridge else None
        if ctx is None:
            return {"wired": False, "local": None, "cloud": None, "max_turns": None}
        return {
            "wired": True,
            "local": getattr(ctx, "max_tool_iterations", None),
            "cloud": getattr(ctx, "max_tool_iterations_cloud", None),
            "cloud_falls_back_to_local": (
                getattr(ctx, "max_tool_iterations_cloud", None) is None
            ),
            "max_turns": getattr(ctx, "max_turns", None),
        }

    async def _floor_state() -> dict:
        """Probe both bash floors off the event loop.

        The probes fork a process each (aa-exec, bwrap) and are memoised for
        the life of the process, so this costs two subprocesses once and a
        dict lookup thereafter — but that once must not block the loop, and
        the aa-exec probe carries a 15s timeout it could in principle reach.

        Falls back to the cache-only view rather than failing the whole
        status payload: a broken probe must not take /api/status down with
        it.
        """
        from prometheus.config.shipped_defaults import resolve_workspace_root
        from prometheus.permissions import confinement as _confinement

        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        sec = cfg.get("security", {}) or {}
        # The SAME resolver __main__.py:169 hands BashTool, so this reports
        # the roots the floor is actually bounded by rather than re-deriving
        # a second answer from the raw key. It never returns empty, so
        # has_workspace is True on every real config; passed rather than
        # hardcoded so this cannot drift if that ever changes.
        roots = resolve_workspace_root(sec)
        kwargs = {
            "read_mode": sec.get("bash_confinement", "auto"),
            "write_mode": sec.get("bash_write_confinement", "auto"),
            "has_workspace": bool(roots),
        }
        try:
            return await asyncio.to_thread(
                lambda: _confinement.floor_report(**kwargs))
        except Exception as exc:  # noqa: BLE001 — status must still render
            logger.warning("floor state could not be probed: %s", exc)
        try:
            # Cache-only second attempt: the probe may be what broke, not the
            # report. A `return` inside the handler above would have retried
            # the same failing call and taken the endpoint down with it.
            return _confinement.floor_report(**kwargs, probe=False)
        except Exception as exc:  # noqa: BLE001
            logger.warning("floor state unavailable entirely: %s", exc)
            # dark is None, never False. Status is what an operator reaches
            # for when something is wrong, and "we could not tell" must not
            # render as "nothing is wrong".
            return {"error": f"floor state unavailable: {exc}", "dark": None}

    def _status_warnings(security_state: dict) -> list[dict[str, str]]:
        """The ``warnings`` list of /api/status. Today one finding: the API token where a floored shell can read
        it (config/api_token.py). Judged on the read-floor state this request already probed, so it costs nothing
        and says exactly what ``security`` says. Never names the token or a token file's path."""
        from prometheus.config.api_token import (
            TOKEN_LOCATION_WARNING_CODE,
            token_location_fix,
            token_location_warning,
        )
        from prometheus.permissions import confinement as _confinement

        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        read_state = ((security_state or {}).get("bash_read_floor") or {}).get("state")
        items: list[dict[str, str]] = []
        try:
            message = token_location_warning(cfg, read_floor_active=read_state == _confinement.STATE_ACTIVE)
        except Exception as exc:  # noqa: BLE001 — status must still render
            logger.warning("token-location check failed: %s", exc)
            message = None
        if message:
            items.append({"code": TOKEN_LOCATION_WARNING_CODE, "level": "warning", "message": message,
                          "fix": token_location_fix()})
        return items

    async def _computer_state() -> dict:
        """The ``computer`` block, probed off the loop like the bash floors.

        THREE DISCIPLINES, COPIED FROM ``_floor_state`` RATHER THAN REINVENTED:

        1. OFF THE EVENT LOOP. The substrate probe opens a unix socket with a
           2s timeout; a status call must not block the loop on it.
        2. A BROKEN PROBE MUST NOT TAKE ``/api/status`` DOWN. The fallback is
           a DIFFERENT, cheaper call — registry reads only, no I/O — not a
           retry of the thing that just failed. Retrying inside the handler
           is how a failing probe takes the endpoint with it.
        3. UNKNOWN IS NOT FALSE. A substrate that could not be probed reports
           ``state: "unknown"``, never ``unavailable`` and never a healthy
           default. Status is what an operator reaches for when something is
           wrong, and "we could not tell" must not render as "nothing is
           wrong".

        WHY THIS BLOCK EXISTS AT ALL: until now the precondition result
        reached no surface — not a log, not a metric, not an endpoint. It
        appeared only as a blocked ``StepResult.reason``, and only when a step
        was attempted. This is the first place the answer exists.
        """
        from prometheus.computer import status as _cstatus

        # The SAME path every other block uses to reach the live registry
        # (bridge -> loop_context -> tool_registry), rather than a second
        # accessor that could drift from it.
        _bridge = getattr(app.state, "ws_bridge", None)
        _ctx = getattr(_bridge, "loop_context", None) if _bridge else None
        tool_registry = getattr(_ctx, "tool_registry", None)
        # The integration's target registry, or None when computer use is off
        # or not wired — distinguishable from `[]` ("a registry exists and
        # declares no target").
        target_registry = getattr(app.state, "computer_targets", None)
        integration = getattr(app.state, "computer_integration", None)
        try:
            substrate = await asyncio.to_thread(_cstatus.substrate_block)
        except Exception as exc:  # noqa: BLE001 — status must still render
            logger.warning("computer substrate unavailable: %s", exc)
            substrate = _cstatus._unknown_substrate(
                f"probe unavailable: {exc.__class__.__name__}")
        return {
            "registered": _cstatus._registered_count(tool_registry),
            "targets": _cstatus._targets(target_registry),
            "substrate": substrate,
            # The driver Integration, from its CACHE — a status read never
            # probes it (GET /api/integrations/computer does, through the TTL).
            # None when no integration is wired.
            "driver": (integration.status_view()
                       if integration is not None else None),
        }

    def _registry() -> Any | None:
        reg = getattr(app.state, "backend_registry", None)
        if reg is not None:
            return reg
        from prometheus.providers.backends import get_registry

        return get_registry()

    def _backends_block() -> dict[str, Any] | None:
        reg = _registry()
        if reg is None:
            return None
        return reg.snapshot()

    @app.get("/api/status")
    async def get_status(request: Request):
        running_sha, tree_head, stale = _staleness()
        # Sprint 2 (OAra config-dark law): report compaction wiring so external
        # audits can detect expected-but-dark. enabled == the assembly-time
        # compactor is constructed AND threaded to this web path; the lcm_*
        # counters expose the durable DAG compactor's activity.
        comp = getattr(app.state, "compactor", None)
        lcm = getattr(app.state, "lcm_engine", None)
        # Gateway liveness. `running` is self-reported and survives a total
        # upstream outage; `reachable` is a real probe against the platform
        # API (None = adapter has no probe / hasn't run one yet).
        gw = getattr(app.state, "gateway_adapter", None)
        if gw is None:
            gateway_block: dict[str, Any] = {"wired": False}
        elif hasattr(gw, "health_snapshot"):
            gateway_block = {"wired": True, **gw.health_snapshot()}
        else:
            gateway_block = {
                "wired": True,
                "running": getattr(gw, "running", None),
                "reachable": getattr(gw, "reachable", None),
            }
        # `state` reflects the LIVE turn state (GRAFT-MOBILE-BRIDGE 6). The
        # bridge drives app.state.agent_state_ref["state"] to thinking/idle per
        # turn; app.state.agent_state is a boot-time string set once and never
        # updated, so reading it made this field permanently "idle". Prefer the
        # live ref, fall back to the string when no bridge is wired (the `web`
        # entrypoint, which runs no agent).
        _state_ref = getattr(app.state, "agent_state_ref", None)
        _live_state = (
            _state_ref.get("state") if isinstance(_state_ref, dict) else None
        ) or getattr(app.state, "agent_state", "idle")
        security_state = await _floor_state()
        hello_now = _hello_payload()
        _paused = pause_state.current()
        _is_operator = _scope(request).unrestricted
        import importlib.util as _importlib_util

        _cfg = app.state.config if isinstance(getattr(app.state, "config", None), dict) else (config if isinstance(config, dict) else {})
        _learning_cfg = _cfg.get("learning") if isinstance(_cfg.get("learning"), dict) else {}
        _vi_cfg = _learning_cfg.get("video_ingest") if isinstance(_learning_cfg.get("video_ingest"), dict) else {}
        _coding_cfg = _cfg.get("coding") if isinstance(_cfg.get("coding"), dict) else {}
        status_payload: dict[str, Any] = {
            "state": _live_state,
            # Pause everything (engine/pause.py): null, or {since, by, reason}.
            "paused": _paused.to_dict() if _paused is not None else None,
            "model": app.state.current_model,
            # WHAT NEEDS THE OPERATOR, as a list a client can show as-is: {code, level, message, fix}. Each item
            # comes from a probe or a check, never from config read back. The bash floors' own `dark` stays in
            # `security` below; this is for findings with no other home.
            "warnings": _status_warnings(security_state),
            # Full config_pins detail: bearer-gated, unlike /health's counts.
            "config_pins": _config_pins_detail(),
            # WS delivery counters. Monotonic since boot. One line an
            # operator can read to answer "is this daemon losing frames?"
            # without attaching a WebSocket client — which was the only way
            # anything about this seam was established.
            "ws_delivery": (
                app.state.ws_bridge.delivery_stats()
                if getattr(app.state, "ws_bridge", None)
                and hasattr(app.state.ws_bridge, "delivery_stats") else None
            ),
            "provider": app.state.current_provider,
            "profile": (
                app.state.profile_state.name
                if getattr(app.state, "profile_state", None) is not None
                else app.state.active_profile
            ),
            "uptime_seconds": time.time() - app.state.start_time,
            # Durable-store hygiene. Tombstones hide sessions and never remove them, so the store
            # fills with conversations no surface will show again — it reached 92% hidden before
            # anyone counted, because nothing reported it. None when there is no store to ask,
            # NOT zeros: "no store" and "a perfectly clean store" are different answers.
            "store": (
                app.state.lcm_engine.conversation_store.store_health()
                if getattr(app.state, "lcm_engine", None) is not None
                and getattr(app.state.lcm_engine, "conversation_store", None) is not None
                else None
            ),
            "running_sha": running_sha,
            "tree_head": tree_head,
            # WHICH CHECKOUT those two shas describe. Additive, same shape as
            # iteration_ceilings. Without it `stale: false` cannot be
            # distinguished from "you deployed a tree this process never reads"
            # — both shas come from the loaded package's own checkout, so they
            # agree perfectly while the update sits in a different clone. See
            # environment.booted_from for the incident.
            "checkout": _booted_from(),
            # WHAT this process loaded, read from the inside: its pid, its venv, whether
            # anything is mapped from a user site, and whether it is dumpable. deploy.sh B5
            # reads it because the daemon is non-dumpable and its /proc/<pid>/maps is
            # root-owned to every other process (security/nondumpable.py).
            "runtime": _runtime_report(),
            "stale": stale,
            # Full two-axis freshness. `stale` is the process-vs-tree axis
            # restated; `tree_vs_origin` is the one it could never see.
            "deployment": _deployment(),
            "compaction": {
                "enabled": comp is not None,
                "lcm_wired": lcm is not None,
                "lcm_total_compactions": getattr(lcm, "_total_compactions", None),
                "lcm_last_compaction_at": getattr(lcm, "_last_compaction_at", None),
            },
            # THE FLOORS AROUND BASH, probed rather than read back from
            # config. Same law as `compaction` above: a key saying a control
            # is on is not evidence it is on, and both floors depend on
            # things config cannot see — a root-loaded AppArmor profile and a
            # kernel that will grant an unprivileged namespace. Before this,
            # neither floor appeared on any surface, so "is bash confined"
            # was answered by reading the config and inferring.
            #
            # `dark` is the field to alert on: asked for, not happening, and
            # bash running anyway.
            "security": security_state,
            # COMPUTER USE — the substrate, probed, both halves separately.
            # Same law as `security` above: a key saying a capability is on is
            # not evidence it is on. Stronger here, because the two halves
            # fail on DIFFERENT transports — input is XTEST over X11,
            # observation is AT-SPI over D-Bus — and the session bus outlives
            # a dead graphical session. So the mixed state is reachable, it
            # looks exactly like the healthy one from inside, and
            # `substrate.state: "act_only"` is the field to alert on: input
            # would dispatch and observation would come back empty.
            #
            # `registered` is the other half of the honest answer. It is 0 on
            # a running daemon today by design — `register_computer_tools` has
            # no call site — so a healthy substrate does NOT mean a model can
            # click.
            "computer": await _computer_state(),
            "gateway": gateway_block,
            # The context window actually in force, resolved through
            # prometheus.context.budget — the SAME call /api/lcm makes, so
            # status and lcm cannot disagree. /api/status previously exposed
            # no budget at all, which is why a wrong one could sit on the
            # Beacon panel unchallenged.
            "context": _context_block(),
            # Skill use, from the load counter (tools/builtin/skill.py). Before
            # it nothing counted a load, and "last used" everywhere was file
            # mtime. {"available": False} when there is no telemetry to ask —
            # not zeros, which would claim nothing was loaded.
            "skill_loads": _skill_loads_block(),
            # Every local backend this install knows about and what each was
            # last seen serving — from the registry's CACHE (no I/O on a status
            # call; `stale` says the TTL lapsed, `probed: false` says nothing
            # was ever asked). One flat model string could not say "4090:
            # Qwen3.8-27B, 32k, vision"; this can. Null when no registry is wired.
            "backends": _backends_block(),
            # The ceilings the loop is ACTUALLY enforcing, read off the same
            # LoopContext object the guard reads (_effective_max_tool_iterations
            # at agent_loop.py:1670) -- not re-resolved from config here. An
            # endpoint that re-ran the resolver would prove the RESOLVER, while
            # leaving "and the loop got the same number" as inference, which is
            # the hop this field exists to close.
            #
            # Named for the loop it describes. This is the web/Beacon context;
            # the telegram/CLI AgentLoop is a SEPARATE construction
            # (daemon.py builds both), kept in step by the startup agreement
            # check there. Calling this "effective" full stop would overclaim.
            "iteration_ceilings": _iteration_ceilings(),
            # FOUNDATION Part 3: node + instance identity. Wire names are a
            # contract with the Beacon iOS client, which decodes both
            # optionally — do not rename. node_pub is the base64 Ed25519
            # public key (the node ID), read from disk state minted at
            # daemon start; instance_id is pinned from the vault marker at
            # boot. Both null until the respective identity exists.
            # Bearer-gated deliberately: neither belongs on /health.
            "node_pub": get_node_pubkey(),
            "instance_id": get_instance_id(),
            # The name and fp hello advertises, from hello's own builder, so the two routes cannot drift
            # (fp is "" until the instance key exists; reading it mints nothing). Siblings of the two
            # above, for a client that tells several Prometheus instances apart.
            "name": hello_now["name"],
            "fp": hello_now["fp"],
        }
        # Runtime capability flags for operator clients (Beacon etc.) so UI affordances
        # like Record Skill or Coding runs can be gated before a user records a clip and
        # discovers a 403/503 after Stop. Omitted for scoped devices, which do not need them.
        if _is_operator:
            status_payload["capabilities"] = {
                "video_ingest": bool(isinstance(_vi_cfg, dict) and _vi_cfg.get("enabled", False)),
                "coding": bool(_coding_cfg.get("enabled", False)),
                "browser": _importlib_util.find_spec("playwright") is not None,
            }
        return status_payload

    # ── Sessions ────────────────────────────────────────────────────

    @app.get("/api/sessions")
    async def list_sessions(request: Request):
        """Durable-first session index (feat/durable-session-index).

        Enumerates from the LCM store — so the list SURVIVES a daemon restart —
        then overlays the in-memory working set, which wins on collision (its
        fields keep their pre-existing live semantics). A durable-only row is a
        restored session (``live: false``): its history is fully servable via
        GET /api/sessions/{id}/messages. With ``sessions.rehydrate: true``
        (feat/session-rehydrate, default off) the next message restores its
        recent durable tail into the live working set too; otherwise the
        model starts fresh — the historical two-stores/no-rehydrate gap.
        Tombstoned ("forgotten") sessions stay hidden until newer activity.
        """
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None

        def _gateway(sid: str) -> str:
            # gateway = the id prefix. The daemon assigns session ids as `<gateway>:<chat_id>`
            # (telegram:123, desktop:smoke), so this is authoritative — the client no longer
            # has to infer it from the prefix itself.
            colon = sid.find(":")
            return sid[:colon] if colon > 0 else "unknown"

        by_id: dict[str, dict] = {}
        if store is not None:
            for row in store.list_sessions():
                sid = row["session_id"]
                by_id[sid] = {
                    "session_id": sid,
                    "gateway": _gateway(sid),
                    "created_at": row["first_timestamp"],
                    "last_active": row["last_timestamp"],
                    "message_count": row["message_count"],
                    "watermark": row["watermark"],
                    # GRAFT-MOBILE-BRIDGE 7: generated after the first exchange
                    # or set via PUT …/title; null until either happens, and a
                    # client falls back to its own snippet.
                    "title": row.get("title"),
                    # Daemon-side so a pin set on one client shows on every
                    # other. Reported as a bool — the store keeps a timestamp,
                    # but no client should have to read presence out of a time.
                    "pinned": row.get("pinned_at") is not None,
                    "live": False,
                }
        if session_mgr:
            for sid, session in session_mgr._sessions.items():
                # watermark = the SAME durable max-rowid cursor GET /api/sessions/{id}/messages
                # returns (reuses max_rowid). last_active = max message timestamp (sort/display).
                # Both fall back to 0 only if LCM isn't wired; any real store error propagates (500).
                by_id[sid] = {
                    "session_id": sid,
                    "gateway": _gateway(sid),
                    "created_at": session.created_at,
                    "last_active": store.max_timestamp(sid) if store is not None else 0.0,
                    "message_count": len(session.messages),
                    "watermark": store.max_rowid(sid) if store is not None else 0,
                    "title": store.get_session_title(sid) if store is not None else None,
                    # This branch REPLACES the durable dict above, so it must
                    # restate pinned — dropping it would make a pin vanish the
                    # moment its session went live.
                    "pinned": store.is_session_pinned(sid) if store is not None else False,
                    "live": True,
                }
        # A device sees only the sessions it owns (the durable rows AND the live
        # overlay are filtered alike); the operator sees them all.
        _mine = _access.owned_ids(_scope(request))
        if _mine is not None:
            by_id = {sid: row for sid, row in by_id.items() if sid in _mine}
        # Chat projects (docs/design/chat-projects.md 3.3): one lookup AFTER both branches, so the live overlay,
        # which replaces the durable dict, cannot drop it.
        _filed = store.chat_projects().projects_of(by_id.keys()) if store is not None and by_id else {}
        for _sid, _row in by_id.items():
            _row["chat_project_id"] = _filed.get(_sid)
        return sorted(
            by_id.values(), key=lambda s: s["last_active"] or 0.0, reverse=True
        )

    @app.post("/api/sessions")
    async def create_session(request: Request):
        """Mint a session id, stamped with its origin gateway.

        Body (optional): ``{"gateway": "desktop"}``.

        Session ids are ``<gateway>:<uuid>`` — the same convention Telegram
        (``telegram:<chat>``), voice, and the bakeoff harness already follow,
        and the one GET /api/sessions parses to report each row's ``gateway``.
        This route previously minted a BARE uuid, so every session created
        from Beacon reported ``gateway: "unknown"`` and rendered as a cryptic
        "UN" chip — 30 of 127 sessions on the live box, all of them ordinary
        desktop chats mislabelled as unidentifiable.

        Defaults to ``desktop`` because this route exists for the desktop/web
        chat surface; a caller that is something else says so explicitly.

        Existing bare-uuid sessions keep working — ids are immutable and the
        gateway parse already falls back to "unknown" for them.
        """
        import re
        import uuid

        gateway = "desktop"
        chat_project_id: Any = None
        try:
            body = await request.json()
            # PRESENT-but-empty is a caller bug, not "unspecified" — it falls
            # through to the charset guard below and 400s rather than silently
            # becoming "desktop". Absent key / no body → the default.
            if isinstance(body, dict) and "gateway" in body:
                gateway = str(body["gateway"] or "").strip()
            if isinstance(body, dict):
                chat_project_id = body.get("chat_project_id")
        except Exception:
            pass  # no/invalid body → the default; this route has no required input
        # Starting in a chat project (docs/design/chat-projects.md 3.2): the owner's only, checked before an id is
        # minted, so a refusal creates nothing.
        if chat_project_id is not None:
            if not isinstance(chat_project_id, str):
                return JSONResponse(status_code=400, content={"error": "chat_project_id must be a string",
                                                              "kind": "bad_request"})
            if not _scope(request).unrestricted:
                return JSONResponse(status_code=403, content={"error": "only the owner may start a conversation "
                                                              "in a project", "kind": "operator_only"})
            _checked = app.state.chat_projects.precheck(chat_project_id)
            if isinstance(_checked, JSONResponse):
                return _checked
            from prometheus.memory.session_kind import is_machine_session as _is_machine

            if _is_machine(f"{str(gateway).strip().lower()}:x"):
                return JSONResponse(status_code=400, content={
                    "error": "a machine session cannot be started in a project", "kind": "machine_session"})

        # The id is parsed by splitting on the FIRST colon, so a colon in the
        # gateway would silently truncate it. Keep the charset boring.
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,31}", gateway, re.I):
            return JSONResponse(
                status_code=400,
                content={
                    "error": f"invalid gateway {gateway!r} — expected 1-32 chars "
                             "of [A-Za-z0-9_-], no colons"
                },
            )

        if gateway.lower() == "bot" and not _scope(request).unrestricted:
            return JSONResponse(
                status_code=403,
                content={
                    "error": "operator_only",
                    "detail": "bot sessions are owner-only",
                },
            )

        sid = f"{gateway.lower()}:{uuid.uuid4()}"
        # A device that mints a session owns it from this moment, before its
        # first message — nobody else can be handed the id in between.
        if not _access.mint(_scope(request), sid):
            return _unknown_session()
        if session_mgr:
            session_mgr.get_or_create(sid)
        if chat_project_id is not None:
            _filed = await app.state.chat_projects.file(sid, chat_project_id)
            if isinstance(_filed, JSONResponse):
                return _filed
            return {"session_id": sid, "gateway": gateway.lower(), "chat_project_id": chat_project_id,
                    "workspace": _filed["workspace"]}
        return {"session_id": sid, "gateway": gateway.lower()}

    # client_msg_ids this daemon has accepted on /api/chat/send, newest last: (session, id) -> the run it answered
    # with. In memory so a retry that arrives while the first is still in flight is caught, and bounded; the
    # stored rows (message_client_ids) answer for anything older or from before a restart.
    from collections import OrderedDict as _OrderedDict

    _sent_client_ids: "_OrderedDict[tuple[str, str], str]" = _OrderedDict()
    _SENT_CLIENT_IDS_MAX = 4096
    # The claims whose first send is still being dispatched: a repeat that arrives meanwhile WAITS for it, and is
    # then answered by how it went (sent: a duplicate; failed: the repeat sends it itself). Answering "sent" at
    # once would tell a client that a message whose dispatch then failed had arrived, and it would never retry.
    _sending_client_ids: dict[tuple[str, str], asyncio.Future] = {}

    def _client_id_stored(session_id: str, client_msg_id: str) -> bool:
        store = _conversation_store()
        try:
            return bool(store is not None and store.has_message_client_id(session_id, client_msg_id))
        except Exception:                        # noqa: BLE001 - a store that cannot say counts as "not seen"
            logger.debug("client_msg_id lookup failed", exc_info=True)
            return False

    @app.post("/api/chat/send")
    async def send_chat(request: Request):
        """Dispatch a user message into a Prometheus session.

        Body: ``{ "session_id": str, "message": str, "idempotency_key"?: str }``
        Returns: ``{ "run_id": str, "status": "sent" }``

        This is the HTTP entry point Beacon's chat surface needs (its tRPC
        ``sessions.send`` router POSTs here first, then falls back to the
        WebSocket bridge). The actual agent work is kicked off as a
        background task on the shared WebSocketBridge — the response streams
        back over the bridge's broadcast so any connected WS client sees
        deltas. The 200 returns as soon as the dispatch is queued.

        Failure modes (fail loud, no silent fallbacks):
          * 400 when ``session_id`` or ``message`` is missing/empty
          * 503 when the daemon hasn't wired a ``ws_bridge`` (e.g. ``web``
            disabled but route still mounted) — explicit so the caller
            doesn't think a queued message succeeded
        """
        # Paused (engine/pause.py): nothing new runs, and the message is not kept to run on resume.
        if (refusal := paused_response(request)) is not None:
            return refusal
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(
                status_code=400,
                content={"error": "invalid JSON body"},
            )

        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400,
                content={"error": "body must be a JSON object"},
            )

        # The three names the in-memory table of recent sends keeps (session, idempotency key, client_msg_id) are
        # short strings: a longer one, or one that is not a string, is a 400, not a 500 and not a pinned table row.
        from prometheus.memory.lcm_conversation_store import CLIENT_MSG_ID_MAX as _CID_MAX

        _limits = {"session_id": 256, "idempotency_key": _CID_MAX, "client_msg_id": _CID_MAX}
        for _field, _max in _limits.items():
            _raw = body.get(_field)
            if _raw is not None and not isinstance(_raw, str):
                return JSONResponse(status_code=400, content={"error": f"{_field} must be a string", "kind": "bad_request"})
            if isinstance(_raw, str) and len(_raw.strip()) > _max:
                return JSONResponse(status_code=400, content={
                    "error": f"{_field} is longer than {_max} characters", "kind": "bad_request"})
        if body.get("message") is not None and not isinstance(body.get("message"), str):
            return JSONResponse(status_code=400, content={"error": "message must be a string", "kind": "bad_request"})
        session_id = (body.get("session_id") or "").strip()
        message = (body.get("message") or "").strip()
        if not session_id:
            return JSONResponse(
                status_code=400,
                content={"error": "session_id is required"},
            )
        if not message:
            return JSONResponse(
                status_code=400,
                content={"error": "message is required and must be non-empty"},
            )

        from prometheus.memory.session_kind import is_bot_session as _is_bot_session

        if _is_bot_session(session_id) and not _scope(request).unrestricted:
            return JSONResponse(
                status_code=403,
                content={"error": "operator_only", "detail": "bot sessions are owner-only"},
            )

        bridge = getattr(app.state, "ws_bridge", None)
        if bridge is None or not hasattr(bridge, "dispatch_user_message"):
            return JSONResponse(
                status_code=503,
                content={
                    "error": "chat dispatch unavailable — ws_bridge not wired",
                },
            )
        if (
            _is_bot_session(session_id)
            and getattr(bridge, "bot_session_runner", None) is None
            and getattr(app.state, "run_bot_session_turn", None) is not None
        ):
            bridge.bot_session_runner = app.state.run_bot_session_turn

        import uuid as _uuid

        idempotency_key = (body.get("idempotency_key") or "").strip() or _uuid.uuid4().hex
        client_msg_id = (body.get("client_msg_id") or "").strip() or None
        mode = body.get("mode") or "agent"  # absent → agent default (never an error)
        if mode not in ("agent", "chat"):
            return JSONResponse(status_code=400, content={"error": f"invalid mode {mode!r} — expected 'agent' or 'chat'"})
        # force-search: validate an optional per-message tool_choice against the live tool
        # registry (unknown tool / malformed → clean 400, same discipline as malformed mode).
        # Absent tool_choice → None, so `mode` resolves it downstream (auto/none).
        from prometheus.api.tool_choice import normalize_tool_choice as _normalize_tc
        _lc = getattr(bridge, "loop_context", None)
        _reg = getattr(_lc, "tool_registry", None)
        _valid = {t.name for t in _reg.list_tools()} if (_reg is not None and hasattr(_reg, "list_tools")) else None
        _tc_raw = body.get("tool_choice")
        try:
            tool_choice = _normalize_tc(_tc_raw, _valid) if _tc_raw is not None else None
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        # Device scoping: from here the session is USED (references resolve against
        # its workspace, then the message is written into it). A device may send to
        # a session it owns or to a brand-new id — which becomes its own — and to
        # nothing else. After validation, so a malformed request claims nothing.
        if not _access.admit(_scope(request), session_id):
            return _unknown_session()
        # Item 6 @-references: ``references: [{type: file|diff|url, target}]``.
        # Resolved BEFORE dispatch so the caller gets the refusal (4xx + reason)
        # instead of a turn that silently ran with less context than the chips
        # promised. A reference never rides a slash command.
        blocks = None
        refs_raw = body.get("references")
        if refs_raw is not None:
            if _is_bot_session(session_id):
                return JSONResponse(
                    status_code=400,
                    content={"error": "file/diff/url references are not supported on bot sessions", "kind": "bad_request"},
                )
            from prometheus.web.references import ReferenceRefused, parse_references
            from prometheus.web.slash_router import parse_slash as _parse_slash

            try:
                refs = parse_references(refs_raw)
                if refs and _parse_slash(message) is not None:
                    raise ReferenceRefused(
                        "bad_request", "references cannot be attached to a slash command"
                    )
            except ReferenceRefused as exc:
                return JSONResponse(status_code=exc.status, content={"error": str(exc), "kind": exc.kind})
            if refs:
                if not hasattr(bridge, "resolve_references"):
                    return JSONResponse(
                        status_code=503,
                        content={"error": "reference resolution unavailable — ws_bridge not wired"},
                    )
                try:
                    blocks = await bridge.resolve_references(session_id, refs)
                except ReferenceRefused as exc:
                    return JSONResponse(status_code=exc.status, content={"error": str(exc), "kind": exc.kind})
        # A repeat of a client_msg_id in the same session is the SAME message: the client sent it, did not hear
        # back, and sent it again. Answer with the first one's run and dispatch nothing. Checked here, after every
        # refusal above (a refused request claims nothing, and a session that is not the caller's has already
        # been turned away, so this cannot say anything about another device's ids), and claimed BEFORE the
        # first await so two requests in flight at once cannot both pass.
        claim = None
        sending: asyncio.Future | None = None
        if client_msg_id:
            claim = (session_id, client_msg_id)
            while (first := _sending_client_ids.get(claim)) is not None:
                await asyncio.shield(first)          # never raises: it is only ever given a result
            seen = _sent_client_ids.get(claim)
            if seen is None and _client_id_stored(session_id, client_msg_id):
                seen = idempotency_key
            if seen is not None:
                return {"run_id": seen, "status": "sent", "duplicate": True}
            _sent_client_ids[claim] = idempotency_key
            while len(_sent_client_ids) > _SENT_CLIENT_IDS_MAX:
                _sent_client_ids.popitem(last=False)
            sending = asyncio.get_running_loop().create_future()
            _sending_client_ids[claim] = sending
        # The turn's VOICE origin, from the credential only (permissions/origins.py): a device the operator
        # marked as a voice node runs its turns under that origin's held capability profile on EVERY route.
        # An unmarked scoped device keeps today's behaviour (None). Never read from the body.
        _origin = None
        _identity = getattr(request.state, "device_identity", None)
        if _identity is not None and not _identity.is_operator:
            from prometheus.permissions.origins import origin_for_identity
            _origin = origin_for_identity(_identity, marked_origin=_devices_or_create().device_origin(_identity.id))
        try:
            await bridge.dispatch_user_message(
                session_id, message, client_msg_id=client_msg_id, mode=mode, tool_choice=tool_choice,
                **({"blocks": blocks} if blocks else {}),
                # A scoped device's commands are default-deny (web/route_access.SCOPED_SLASH_COMMANDS). The keyword
                # rides only when it is False, so a duck-typed bridge that predates it still works.
                **({} if _scope(request).unrestricted else {"operator": False}),
                **({"origin": _origin} if _origin else {}),
            )
        except BaseException:
            # Not sent: a retry must be able to send it.
            if claim is not None:
                _sent_client_ids.pop(claim, None)
            raise
        finally:
            if claim is not None and sending is not None:
                if _sending_client_ids.get(claim) is sending:
                    del _sending_client_ids[claim]
                if not sending.done():
                    sending.set_result(None)
        return {"run_id": idempotency_key, "status": "sent"}

    @app.post("/api/chat/interrupt")
    async def interrupt_chat(request: Request):
        """Stop the running agent turn in a session — the chat Stop button.

        Body: ``{ "session_id": str }``
        Returns: ``{ "session_id": str, "stopped": bool }`` — ``stopped`` is
        false when no turn is running (idempotent; stopping a quiet session is
        not an error). HTTP twin of the WS ``interrupt`` frame, same transport
        split as send: Beacon POSTs commands, outcomes stream over the bridge
        (all clients see the broadcast ``chat_done{interrupted:true}``).

        Failure modes (parity with /api/chat/send):
          * 400 when ``session_id`` is missing/empty
          * 503 when the daemon hasn't wired a ``ws_bridge``
        """
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        session_id = (body.get("session_id") or "").strip()
        if not session_id:
            return JSONResponse(status_code=400, content={"error": "session_id is required"})
        bridge = getattr(app.state, "ws_bridge", None)
        if bridge is None or not hasattr(bridge, "interrupt_turn"):
            return JSONResponse(
                status_code=503,
                content={"error": "chat interrupt unavailable — ws_bridge not wired"},
            )
        holds = hasattr(bridge, "held_count")
        if not _access.owns(_scope(request), session_id):
            # Stopping a quiet session is already "stopped: false, not an error", so
            # a session that is not the caller's gets exactly that answer — and
            # nothing is stopped.
            return {"session_id": session_id, "stopped": False, **({"held": 0} if holds else {})}
        stopped = bridge.interrupt_turn(session_id)
        # Stop means stop: the messages that were waiting behind the turn are held, not answered, and
        # ``held`` says how many the session now holds (POST /api/chat/send-on sends them on). Additive, and
        # only from a bridge that holds them.
        if holds:
            return {"session_id": session_id, "stopped": stopped, "held": bridge.held_count(session_id)}
        return {"session_id": session_id, "stopped": stopped}

    @app.post("/api/chat/send-on")
    async def send_on_chat(request: Request):
        """Send on the messages a Stop held in a session: the one tap after Stop.

        Body: ``{ "session_id": str }``
        Returns: ``{ "session_id": str, "sent": int }`` — how many held messages
        were sent on. Each runs as the turn it would have run, in order, and is
        not added to the chat again (it is already there). A turn running now
        is not disturbed: they wait behind it. ``sent: 0`` when nothing is held,
        when the session is not the caller's, and while paused (they stay held).
        Outcomes stream over the bridge like any turn (``turn_waiting``, then
        the turns' frames).

        Failure modes (parity with /api/chat/interrupt):
          * 400 when ``session_id`` is missing/empty
          * 503 when the daemon hasn't wired a ``ws_bridge``
        """
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        session_id = (body.get("session_id") or "").strip()
        if not session_id:
            return JSONResponse(status_code=400, content={"error": "session_id is required"})
        bridge = getattr(app.state, "ws_bridge", None)
        if bridge is None or not hasattr(bridge, "send_on"):
            return JSONResponse(
                status_code=503,
                content={"error": "send-on unavailable — ws_bridge not wired"},
            )
        if not _access.owns(_scope(request), session_id):
            return {"session_id": session_id, "sent": 0}
        return {"session_id": session_id, "sent": await bridge.send_on(session_id)}

    @app.get("/api/sessions/{session_id}/waiting")
    async def session_waiting(session_id: str, request: Request):
        """The session's messages that have no answer yet: what Beacon shows as "1 message waiting".

        Returns the ``turn_waiting`` frame's payload: ``{ session_id, running: bool, waiting: int,
        held: [row_id, ...] }``. ``waiting`` counts messages queued behind a running turn; ``held`` lists,
        oldest first, the rows of those a Stop held back (not answered; POST /api/chat/send-on sends them
        on). Held is kept in memory: after a daemon restart a held message is an ordinary unanswered row.
        A session that is not the caller's answers like a quiet one.
        """
        session_id = session_id.strip()
        bridge = getattr(app.state, "ws_bridge", None)
        quiet = {"session_id": session_id, "running": False, "waiting": 0, "held": []}
        if bridge is None or not hasattr(bridge, "waiting_state"):
            return JSONResponse(
                status_code=503,
                content={"error": "waiting state unavailable — ws_bridge not wired"},
            )
        if not _access.owns(_scope(request), session_id):
            return quiet
        return bridge.waiting_state(session_id)

    @app.post("/api/paperclip/wake")
    async def paperclip_wake(request: Request):
        """Paperclip heartbeat webhook — target for Paperclip's ``http`` adapter.

        Body: the adapter's wake payload
        ``{ "runId": str, "agentId": str, "companyId"?: str, "context"?: {...} }``
        Returns: ``{ "status": "accepted", "run_id": str }``

        Fire-and-forget by contract: Paperclip's ``http`` adapter never reads
        this response body, so the 200 returns as soon as the heartbeat task is
        spawned; every observable outcome (checkout, status PATCH, comments,
        cost events) flows through the Paperclip REST API from the gateway
        (see prometheus.gateway.paperclip). Bearer auth comes from the standard
        ``/api/`` middleware — configure the adapter's ``headers`` with
        ``Authorization: Bearer <PROMETHEUS_API_TOKEN>``.

        Failure modes (fail loud):
          * 503 when ``gateway.paperclip.enabled`` is false / gateway unwired
          * 400 on malformed JSON or a body missing ``runId``/``agentId``
        """
        # Paused (engine/pause.py): nothing new runs, and the message is not kept to run on resume.
        if (refusal := paused_response(request)) is not None:
            return refusal
        gateway = getattr(app.state, "paperclip_gateway", None)
        if gateway is None or not hasattr(gateway, "start_heartbeat"):
            return JSONResponse(
                status_code=503,
                content={
                    "error": "paperclip gateway not enabled — set "
                    "gateway.paperclip.enabled (and api_url) then restart"
                },
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict):
            return JSONResponse(
                status_code=400, content={"error": "body must be a JSON object"}
            )
        try:
            wake = gateway.parse_wake(body)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        gateway.start_heartbeat(wake)
        return {"status": "accepted", "run_id": wake.run_id}

    @app.get("/api/sessions/{session_id}/messages")
    async def get_messages(session_id: str, since: str | None = None,
                           limit: str | None = None, before: str | None = None):
        """Durable conversation history from the LCM store.

        Response: ``{ "messages": [...], "watermark": <int> }``. Each message is
        ``{message_id: <int>, ordinal: <int>, session_id, role, content, provenance,
        is_trusted, timestamp}``.

        * ``message_id`` is the durable LCM rowid — **monotonic, unique, restart-stable**
          (the store is append-only). It is BOTH the canonical identity AND the cursor.
        * ``provenance`` says WHO originated the turn; ``role`` does not. Runtime
          injections (``file_mutation_verifier``, ``task_supervisor``, ``cron``, …) are
          persisted as ``role: "user"`` because that is their wire role to the model,
          and a client that renders role alone shows them as chat bubbles the human
          never typed. Filter or badge on ``provenance != "user"``. ``is_trusted``
          distinguishes machinery-authored injections (true) from third-party data
          the model must treat as untrusted (false). An ordinary assistant reply is
          always true (``_wire_is_trusted``); the stored flag is not set on those.
        * ``ordinal`` is ``turn_index``: the message's prompt position, unique within its
          session (docs/audits/LCM-TURN-INDEX-DUPLICATES.md). It orders a session the way
          the model saw it, which can differ from ``message_id`` order when a message
          sent mid-turn was persisted before its turn's tail. It is a display order, not
          an identity: key and page on ``message_id``.
        * ``timestamp`` is display-only — a whole turn can share one timestamp; order by
          ``message_id`` instead.
        * top-level ``watermark`` is the session's current max ``message_id`` (so a client
          knows it is caught up even when an incremental read is empty).

        ``?since=<message_id>`` returns only messages with ``rowid > since`` (incremental
        sync). FAIL LOUD: an unparseable ``since`` is a 400 — never silently ignored.

        Pagination (GRAFT-MOBILE-BRIDGE 5), without touching ``?since=`` semantics:

        * ``?limit=<int>`` (clamped 1..500) — alone: the NEWEST ``limit`` rows,
          ascending. With ``since``: bounds the forward read.
        * ``?before=<row_id>`` — rows with ``rowid < before``, walking backwards;
          ``limit`` defaults to 500 here (a backwards walk is always a page).
        * ``since`` + ``before`` together → 400. Different questions.
        * The response gains ``has_more`` on every path — including the no-param
          full read, whose old internal 10,000-row cap used to truncate
          SILENTLY; now the cap still applies but ``has_more: true`` says so.
        """
        lcm = getattr(app.state, "lcm_engine", None)
        if lcm is None:
            return JSONResponse(
                status_code=503,
                content={"error": "conversation store unavailable — lcm_engine not wired"},
            )
        store = lcm.conversation_store

        since_id = 0
        if since is not None:
            try:
                since_id = int(since)
            except (TypeError, ValueError):
                return JSONResponse(
                    status_code=400,
                    content={"error": f"invalid 'since' cursor {since!r}: expected an integer message_id"},
                )

        limit_val: int | None = None
        if limit is not None:
            try:
                limit_val = max(1, min(500, int(limit)))  # clamp, per the spec
            except (TypeError, ValueError):
                return JSONResponse(
                    status_code=400,
                    content={"error": f"invalid 'limit' {limit!r}: expected an integer"},
                )
        before_val: int | None = None
        if before is not None:
            try:
                before_val = int(before)
            except (TypeError, ValueError):
                return JSONResponse(
                    status_code=400,
                    content={"error": f"invalid 'before' cursor {before!r}: expected an integer message_id"},
                )
        if since is not None and before is not None:
            return JSONResponse(
                status_code=400,
                content={"error": "'since' and 'before' are different questions — pass one"},
            )

        if before_val is not None or (limit_val is not None and since is None):
            # Newest-anchored page: the mobile cold open and its scroll-back.
            parts, has_more = store.messages_page(
                limit=limit_val if limit_val is not None else 500,
                before=before_val, session_id=session_id, include_compacted=True,
            )
        else:
            # The forward read, unchanged — except the old internal 10,000-row
            # cap used to truncate SILENTLY; fetching cap+1 makes has_more say
            # so instead.
            cap = limit_val if limit_val is not None else 10_000
            parts = store.messages_after_id(since_id, limit=cap + 1,
                                            session_id=session_id, include_compacted=True)
            has_more = len(parts) > cap
            if has_more:
                parts = parts[:cap]
        # Correlation ids for optimistic client rows (audit P9.6 / Beacon#144), fetched in ONE
        # query for the whole page rather than one per row — history is paginated and a per-message
        # lookup would turn a single read into N. Empty dict when unwired or nothing recorded, so
        # the field below is simply omitted and older clients see a byte-identical response.
        try:
            client_ids = store.get_message_client_ids(session_id)
        except Exception:
            logger.debug("client_msg_id lookup failed", exc_info=True)
            client_ids = {}
        messages = [
            {
                "message_id": p.row_id,
                "ordinal": p.turn_index,
                "session_id": session_id,
                "role": p.role,
                "content": p.content,
                "content_json": p.content_json,
                # Omitted, not null, when this row has no id — same omit-don't-null contract as
                # row_id on chat_done, so an older client's decoder is unchanged and a newer one
                # can tell "no id recorded" from "id is the empty string" (which is never stored).
                **({"client_msg_id": client_ids[p.row_id]}
                   if client_ids.get(p.row_id) else {}),
                # Who actually originated this turn. ``role`` alone cannot say:
                # the runtime injects several user-ROLE turns that no human
                # typed (file-mutation-verifier summaries, periodic nudges,
                # orchestrator feedback, task-supervisor output), and without
                # this a client renders them as the user's own chat bubbles.
                # "user" = a real human. See from_injected / Provenance.
                "provenance": getattr(p, "provenance", "user") or "user",
                "is_trusted": _wire_is_trusted(p),
                "timestamp": p.timestamp,
            }
            for p in parts
        ]
        return {"messages": messages, "watermark": store.max_rowid(session_id),
                "has_more": has_more}

    @app.delete("/api/sessions/{session_id}")
    async def clear_session(session_id: str):
        # "Forget session": REMOVE the in-memory entry AND write a durable
        # tombstone, so the forget survives a daemon restart now that
        # GET /api/sessions enumerates from the LCM store. NOT
        # session_mgr.clear() — that only empties the message list and leaves
        # the entry listed. Durable LCM rows are append-only and deliberately
        # left intact; the tombstone merely hides the session from the index
        # until it has newer activity (stable gateway ids must resurface when
        # they speak again). See SessionManager.remove() /
        # LCMConversationStore.tombstone_session().
        if session_mgr:
            session_mgr.remove(session_id)
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is not None:
            store.tombstone_session(session_id)
        return {"ok": True}

    _NO_MEMORY_STORE = (
        "no memory store is running, so facts learned from this chat could not be listed or retracted"
    )

    def _derived_handles():
        """The memory store and wiki compiler the daemon built, or ``(None, None)`` when memory is off."""
        memory_store = getattr(app.state, "memory_store", None)
        if memory_store is None:
            return None, None
        wiki_compiler = getattr(app.state, "wiki_compiler", None)
        if wiki_compiler is None:
            from prometheus.memory.wiki_compiler import WikiCompiler

            wiki_compiler = WikiCompiler(store=memory_store)
        return memory_store, wiki_compiler

    @app.get("/api/sessions/{session_id}/purge-preview")
    async def purge_preview(session_id: str, forget_notes: bool = False):
        """What ``POST /api/sessions/{id}/purge`` would remove, without removing anything.

        A purge is irreversible, so a client shows this and asks again before confirming. Besides the
        chat itself it lists what the assistant LEARNED from it: facts learned only from this chat
        (they go), facts a surviving chat also supports (they stay, minus this chat as a source), the
        wiki and insight pages that follow, and filed answers that mention a removed entity and are
        left for the owner to review. ``/note`` facts tied to the chat stay and are listed as
        ``notes_kept``; ``?forget_notes=true`` previews the purge that also forgets them.
        ``not_covered`` says what a purge does not reach.

        Read-only by construction: planning writes no row and no file.
        """
        from prometheus.memory.purge_derived import NOT_COVERED, plan_retraction

        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse(status_code=503, content={
                "error": "no LCM store; nothing to preview", "session_id": session_id})
        memory_store, wiki_compiler = _derived_handles()
        if memory_store is None:
            derived: dict[str, Any] = {"available": False, "reason": _NO_MEMORY_STORE}
        else:
            plan = await asyncio.to_thread(
                plan_retraction, session_id, conversation_store=store,
                memory_store=memory_store, wiki_root=wiki_compiler.wiki_root,
                forget_notes=forget_notes)
            derived = plan.to_preview()
        return {
            "session_id": session_id,
            "messages": store.count_all(session_id),
            "branches": [f["session_id"] for f in store.list_session_forks(session_id)],
            "derived": derived,
            "not_covered": list(NOT_COVERED),
            "reversible": False,
        }

    @app.post("/api/sessions/{session_id}/purge")
    async def purge_session(session_id: str, request: Request):
        """IRREVERSIBLY delete a session's content (#353). Body: {"confirm": "<session_id>"}.

        Optional ``"forget_notes": true`` also forgets the ``/note`` facts tied to the chat (default
        false: notes stay). Anything but a boolean there is a 400, and nothing is purged.

        DELETE /api/sessions/{id} is a tombstone: it hides a session and leaves
        the rows. That is the right answer to "clear my list" and the wrong one
        to "I pasted a customer's details in there" — and the second question is
        the one a self-hosted user expects a local database to be able to answer.

        The confirm field is friction on purpose. Naming the session twice is
        cheap for a deliberate purge and impossible for an accidental one; there
        is no undo behind this.

        Forks are NOT followed. A branch holds its own copies, so it survives —
        reported as `branches` so the caller can purge those too rather than
        discover them later.

        What the assistant LEARNED from the chat goes with it: a fact learned only
        from this chat is deleted, a fact a surviving chat also supports stays
        without this chat as a source, and the wiki and insight pages follow
        (memory/purge_derived.py). That runs first, so a failure leaves the chat
        untouched; ``GET .../purge-preview`` shows it before the owner confirms.
        """
        try:
            body = await request.json()
        except Exception:
            body = {}
        if not isinstance(body, dict) or body.get("confirm") != session_id:
            return JSONResponse(status_code=400, content={
                "error": "purge requires {\"confirm\": \"<session_id>\"} matching the path",
                "session_id": session_id,
            })
        forget_notes = body.get("forget_notes", False)
        if not isinstance(forget_notes, bool):
            return JSONResponse(status_code=400, content={
                "error": "forget_notes must be true or false; nothing was purged",
                "session_id": session_id,
            })
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            # NOT {"ok": true}: with no store nothing was purged, and saying
            # otherwise is the failure #349 was about.
            return JSONResponse(status_code=503, content={
                "error": "no LCM store; nothing was purged", "session_id": session_id})
        from prometheus.memory.purge_derived import (
            NOT_COVERED,
            retract_before_purge,
            sweep_after_purge,
        )

        branches = [f["session_id"] for f in store.list_session_forks(session_id)]

        # What the assistant LEARNED from this chat goes first. The chat's message ids are how a fact
        # names its sources, and they cannot be mapped back to a chat once the rows are deleted. A
        # failure here stops the purge before it starts: the chat is untouched and a retry is safe.
        memory_store, wiki_compiler = _derived_handles()
        plan = None
        derived: dict[str, Any]
        if memory_store is None:
            logger.warning(
                "purge %s: %s; facts learned from it were NOT retracted", session_id, _NO_MEMORY_STORE)
            derived = {"available": False, "reason": _NO_MEMORY_STORE}
        else:
            try:
                plan, applied = await asyncio.to_thread(
                    retract_before_purge, session_id, conversation_store=store,
                    memory_store=memory_store, wiki_compiler=wiki_compiler,
                    forget_notes=forget_notes)
            except Exception:
                logger.exception(
                    "purge %s: retracting what was learned from it failed; nothing was purged", session_id)
                return JSONResponse(status_code=500, content={
                    "error": "what was learned from this chat could not be retracted; nothing was purged",
                    "session_id": session_id})
            derived = {"available": True, **applied}

        counts = store.purge_session(session_id)
        if plan is not None:
            # A fact the extractor wrote from these messages while the purge was running.
            try:
                late = await asyncio.to_thread(
                    sweep_after_purge, plan, conversation_store=store,
                    memory_store=memory_store, wiki_compiler=wiki_compiler)
                derived["late_sweep"] = {"ok": True, "facts_removed": late["facts_removed"]}
            except Exception:
                logger.exception("purge %s: the final sweep for late-written facts failed", session_id)
                derived["late_sweep"] = {
                    "ok": False, "error": "the final sweep for facts written during the purge failed"}
        if session_mgr:
            session_mgr.remove(session_id)
        return {"ok": True, "session_id": session_id, "purged": counts, "derived": derived,
                "not_covered": list(NOT_COVERED), "branches": branches, "reversible": False}

    @app.put("/api/sessions/{session_id}/title")
    async def set_session_title(session_id: str, request: Request):
        """Manual rename (GRAFT-MOBILE-BRIDGE 7). Body: ``{"title": str}``.

        Writes the same ``session_titles`` row auto-generation fills, and wins
        over it permanently: generation only ever fills absence. An empty or
        whitespace title CLEARS the stored title (the next first-exchange turn
        may regenerate one), so a client can offer "reset to automatic".
        Clipped server-side to the same ≤48-char contract generation obeys —
        one limit, one place, both writers.
        """
        from prometheus.engine.session_titles import clip_title

        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse(
                {"error": "no durable store — titles unavailable"}, status_code=503
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        raw = body.get("title") if isinstance(body, dict) else None
        if raw is not None and not isinstance(raw, str):
            return JSONResponse({"error": "title must be a string"}, status_code=400)
        title = clip_title(raw or "")
        store.set_session_title(session_id, title)
        return {"ok": True, "session_id": session_id, "title": title or None}

    @app.put("/api/sessions/{session_id}/pin")
    async def set_session_pin(session_id: str, request: Request):
        """Pin or unpin a session. Body: ``{"pinned": bool}``.

        DAEMON-SIDE ON PURPOSE. Beacon Desktop already pins, in its own local
        settings, so a pin set at the desk never reached the phone and the two
        surfaces disagreed about the same conversation. A pin is a property of
        the CONVERSATION, like its title — so it lives with the conversation and
        every client sees the same answer.

        Unpinning deletes the row; ``GET /api/sessions`` reports ``pinned`` as a
        plain bool so a client never has to interpret a timestamp.
        """
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse(
                {"error": "no durable store — pins unavailable"}, status_code=503
            )
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        raw = body.get("pinned") if isinstance(body, dict) else None
        if not isinstance(raw, bool):
            return JSONResponse(
                {"error": "pinned must be true or false"}, status_code=400
            )
        store.set_session_pinned(session_id, raw)
        return {"ok": True, "session_id": session_id, "pinned": raw}

    @app.post("/api/sessions/{session_id}/fork")
    async def fork_session(session_id: str, request: Request):
        """Fork a conversation at a point (B4). Body: ``{"at_rowid": int, "session_id"?: str}``.

        A fork is a NEW SESSION holding copies of history up to and including ``at_rowid``. That
        is the whole design (see #340): every consumer — `?since=` cursors, LCM assembly, FTS,
        the linear gateways — keeps working unchanged, because a fork is not a new shape, it is
        another session.

        Edit-and-retry composes from this and needs no daemon support of its own: fork at the
        message BEFORE the one being edited, then send the edited text into the fork. The daemon
        never has to know an edit happened.

        The new id inherits the origin's gateway prefix so it lands in the same surface the
        original belongs to; a caller may supply its own instead.
        """
        import uuid as _uuid

        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse({"error": "no durable store — fork unavailable"}, status_code=503)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": "body must be a JSON object"}, status_code=400)
        raw = body.get("at_rowid")
        try:
            at_rowid = int(raw)
        except (TypeError, ValueError):
            return JSONResponse({"error": "at_rowid must be an integer"}, status_code=400)

        new_id = body.get("session_id")
        if new_id is not None and (not isinstance(new_id, str) or not new_id.strip()):
            return JSONResponse({"error": "session_id must be a non-empty string"}, status_code=400)
        server_minted = not new_id
        if server_minted:
            prefix = session_id.split(":", 1)[0] if ":" in session_id else "session"
            new_id = f"{prefix}:{_uuid.uuid4().hex}"
        if new_id == session_id:
            # Forking onto itself would interleave copies with the original's own history.
            return JSONResponse({"error": "a fork cannot target its own origin"}, status_code=400)
        # The fork copies the origin's history INTO new_id, so new_id must be the caller's
        # to take: a device may fork into a fresh id (which becomes its own) and never into
        # a session that already exists — that would write the origin's content into it.
        _taken = (_access.mint if server_minted else _access.admit)(_scope(request), new_id)
        if not _taken:
            return _unknown_session()

        try:
            record = store.fork_session(session_id, at_rowid, new_id)
        except ValueError as exc:
            # Nothing at or before that point — a caller error, not an empty fork. Returning an
            # empty session would look like success and behave like a lost conversation.
            return JSONResponse({"error": str(exc)}, status_code=404)
        return record

    @app.get("/api/sessions/{session_id}/fork")
    async def get_session_fork(session_id: str):
        """Both directions of the link: where this session came FROM, and what was forked from it."""
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return {"session_id": session_id, "origin": None, "forks": []}
        return {
            "session_id": session_id,
            "origin": store.get_session_fork(session_id),
            "forks": store.list_session_forks(session_id),
        }

    def _session_hold(session_id: str) -> str | None:
        """The profile this session's device is held to, or None."""
        return _devices_or_create().session_hold(session_id) if _devices() is not None else None

    @app.get("/api/sessions/{session_id}/profile")
    async def get_session_profile(session_id: str):
        """Which profile this session runs under, and WHY.

        `source` is the point: `session` means someone chose it for this conversation,
        `global` means it follows the daemon-wide active profile, and `held` means its device is held to a
        profile, which no binding can change (PUT /api/devices/{id}/profile). Returning only the
        effective name would make "chosen" and "inherited" indistinguishable — and a
        client cannot offer "reset to automatic" for a value it cannot tell apart from
        a default.
        """
        held = _session_hold(session_id)
        if held:
            # Its device is held to a profile, which wins over any binding and cannot be changed here.
            return {"session_id": session_id, "profile": held, "effective": held, "source": "held",
                    "dangling": profile_state is None or profile_state._store.get(held) is None}
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        bound = store.get_session_profile(session_id) if store is not None else None
        global_name = getattr(profile_state, "name", None) if profile_state else None
        known = bound is not None and profile_state is not None and profile_state._store.get(bound) is not None
        return {
            "session_id": session_id,
            "profile": bound,
            "effective": bound if known else global_name,
            "source": "session" if known else "global",
            # A binding whose profile no longer exists is reported, not hidden: the
            # session silently runs on the global profile and the client should say so.
            "dangling": bool(bound) and not known,
        }

    # ── Session workspace (item W, 2026-09-01) ─────────────────────────
    # A conversation's working directory. The gate follows the session: when
    # set, it is that conversation's write boundary, its bash lock, where
    # relative paths resolve, and where project instruction files are read.
    # Setting it is therefore a security-relevant write, validated here.
    from prometheus.context.workspace import validate_workspace_path as _validate_workspace

    def _git_touch(session_id: str) -> None:
        """The binding changed: owner devices watching this session's git state are told if it differs now."""
        watch = getattr(app.state, "git_watch", None)
        if watch is not None:
            watch.touch(session_id)

    @app.get("/api/sessions/{session_id}/workspace")
    async def get_session_workspace(session_id: str):
        """The effective working directory for this session and where it came
        from: ``session`` (bound over REST or /workspace) or ``daemon`` (the
        process cwd and the configured workspace roots). ``work_folder`` is the
        folder an unbound session works in: the first workspace root when the
        daemon's own cwd is outside every root, else that cwd (as /workspace says)."""
        from prometheus.config.shipped_defaults import resolve_workspace_root
        from prometheus.context.workspace import default_work_folder

        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        bound = store.get_session_workspace(session_id) if store is not None else None
        roots = resolve_workspace_root(config.get("security", {}) or {})
        return {
            "session_id": session_id,
            "workspace": bound,
            "source": "session" if bound else "daemon",
            "daemon_cwd": str(Path.cwd()),
            "work_folder": str(default_work_folder(config.get("security", {}) or {}) or Path.cwd()),
            "daemon_workspace_roots": roots if isinstance(roots, list) else [roots],
        }

    @app.put("/api/sessions/{session_id}/workspace")
    async def set_session_workspace(session_id: str, request: Request):
        """Bind this session to a working directory. Body: ``{"path": str}``;
        blank CLEARS it. Refused unless the path is absolute, an existing
        directory, not the filesystem root, and not under ``security.denied_paths``.
        Takes effect on the session's next turn."""
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse({"error": "no durable store — session workspaces unavailable"}, status_code=503)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        raw = body.get("path") if isinstance(body, dict) else None
        if raw is not None and not isinstance(raw, str):
            return JSONResponse({"error": "path must be a string"}, status_code=400)
        raw = (raw or "").strip()
        if not raw:
            store.set_session_workspace(session_id, "", set_by="rest")
            logger.info("session workspace CLEARED for %s (rest)", session_id)
            _git_touch(session_id)
            return {"ok": True, "session_id": session_id, "workspace": None}
        resolved, why = _validate_workspace(raw, config.get("security", {}) or {})
        if resolved is None:
            return JSONResponse({"error": why}, status_code=400)
        store.set_session_workspace(session_id, str(resolved), set_by="rest")
        # Security-relevant: the write boundary of a conversation changed. Say so
        # where an operator reading the journal will see it.
        logger.warning("session workspace SET for %s → %s (rest) — this is now that "
                       "conversation's write boundary", session_id, resolved)
        _git_touch(session_id)
        return {"ok": True, "session_id": session_id, "workspace": str(resolved)}

    @app.delete("/api/sessions/{session_id}/workspace")
    async def clear_session_workspace(session_id: str):
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse({"error": "no durable store — session workspaces unavailable"}, status_code=503)
        store.set_session_workspace(session_id, "", set_by="rest")
        logger.info("session workspace CLEARED for %s (rest)", session_id)
        _git_touch(session_id)
        return {"ok": True, "session_id": session_id, "workspace": None}

    # ── File checkpoints (item 4, 2026-09-01) ─────────────────────────
    # One per turn, for sessions with a workspace: list them, inspect what a
    # restore would touch, restore. Restore names the checkpoint twice —
    # cheap deliberately, impossible by accident, no undo behind it beyond
    # the next turn's checkpoint.
    def _checkpoints():
        return getattr(app.state, "checkpoint_store", None)

    @app.get("/api/sessions/{session_id}/checkpoints")
    async def list_session_checkpoints(session_id: str):
        store = _checkpoints()
        if store is None:
            return JSONResponse({"error": "file checkpoints are not enabled on this daemon"}, status_code=503)
        return {"session_id": session_id, "checkpoints": store.list(session_id)}

    @app.get("/api/sessions/{session_id}/checkpoints/{checkpoint_id}")
    async def get_session_checkpoint(session_id: str, checkpoint_id: str):
        """The checkpoint and, computed now, what restoring it would change."""
        store = _checkpoints()
        if store is None:
            return JSONResponse({"error": "file checkpoints are not enabled on this daemon"}, status_code=503)
        rec = store.get(checkpoint_id)
        if rec is None or rec.session_id != session_id:
            return JSONResponse({"error": f"no checkpoint {checkpoint_id!r} on session {session_id!r}"}, status_code=404)
        import asyncio as _asyncio
        diff = await _asyncio.to_thread(store.diff, checkpoint_id)
        return {**rec.summary(), "files_detail": rec.files_detail, "skipped_detail": rec.skipped_detail, "diff": diff}

    @app.get("/api/sessions/{session_id}/checkpoints/{checkpoint_id}/unified-diff")
    async def get_session_checkpoint_unified_diff(
        session_id: str,
        checkpoint_id: str,
        to: str | None = None,
    ):
        """Per-file unified diff from *checkpoint_id* to checkpoint *to* (or the live tree)."""
        store = _checkpoints()
        if store is None:
            return JSONResponse({"error": "file checkpoints are not enabled on this daemon"}, status_code=503)
        rec = store.get(checkpoint_id)
        if rec is None or rec.session_id != session_id:
            return JSONResponse({"error": f"no checkpoint {checkpoint_id!r} on session {session_id!r}"}, status_code=404)
        if to is not None:
            rec_to = store.get(to)
            if rec_to is None or rec_to.session_id != session_id:
                return JSONResponse({"error": f"no checkpoint {to!r} on session {session_id!r}"}, status_code=404)
        import asyncio as _asyncio
        from prometheus.checkpoints.store import CheckpointRefused

        try:
            return await _asyncio.to_thread(store.unified_diff, checkpoint_id, to)
        except KeyError as exc:
            return JSONResponse({"error": f"checkpoint not found: {exc.args[0]!r}"}, status_code=404)
        except CheckpointRefused as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)

    @app.post("/api/sessions/{session_id}/checkpoints/{checkpoint_id}/restore")
    async def restore_session_checkpoint(session_id: str, checkpoint_id: str, request: Request):
        """Body: ``{"confirm": "<checkpoint_id>", "dry_run": false}``. Puts the
        workspace's files back as they were before that turn: changed and
        deleted files rewritten from their blobs, files created since removed.
        ``dry_run`` reports the same lists and touches nothing."""
        store = _checkpoints()
        if store is None:
            return JSONResponse({"error": "file checkpoints are not enabled on this daemon"}, status_code=503)
        rec = store.get(checkpoint_id)
        if rec is None or rec.session_id != session_id:
            return JSONResponse({"error": f"no checkpoint {checkpoint_id!r} on session {session_id!r}"}, status_code=404)
        try:
            body = await request.json()
        except Exception:
            body = None
        if not isinstance(body, dict):
            return JSONResponse({"error": "expected a JSON body {confirm, dry_run?}"}, status_code=400)
        dry_run = bool(body.get("dry_run", False))
        if not dry_run and body.get("confirm") != checkpoint_id:
            return JSONResponse({"error": "confirm must equal the checkpoint id — a restore overwrites files"}, status_code=400)
        # The workspace a restore writes is the conversation's own binding, never the one the checkpoint records:
        # the store refuses a checkpoint taken anywhere else (checkpoints/store.py, "What a restore trusts").
        lcm = getattr(app.state, "lcm_engine", None)
        conversations = lcm.conversation_store if lcm is not None else None
        if conversations is None:
            return JSONResponse({"error": "no durable store — session workspaces unavailable"}, status_code=503)
        workspace = conversations.get_session_workspace(session_id)
        if not workspace:
            return JSONResponse({"error": f"session {session_id!r} has no workspace now: bind it to {rec.workspace} "
                                          "to restore this checkpoint"}, status_code=409)
        import asyncio as _asyncio
        try:
            result = await _asyncio.to_thread(store.restore, checkpoint_id, workspace=workspace, dry_run=dry_run)
        except Exception as exc:
            return JSONResponse({"error": f"restore refused: {exc}"}, status_code=409)
        if not dry_run:
            logger.warning("checkpoint %s RESTORED on %s: %d file(s) rewritten, %d deleted, %d error(s)",
                           checkpoint_id, session_id, len(result["restored"]), len(result["deleted"]), len(result["errors"]))
        return result

    @app.put("/api/sessions/{session_id}/profile")
    async def set_session_profile(session_id: str, request: Request):
        """Bind this session to a profile. Body: ``{"profile": str}``; blank CLEARS it.

        The name is validated against the real profile store and an unknown one is a
        400 with the valid names listed. Storing it unchecked would bind a session to
        something that can never resolve, and the failure would surface later as
        "why is this conversation not using my profile" with nothing to point at.
        """
        held = _session_hold(session_id)
        if held:
            return JSONResponse({"error": f"this conversation belongs to a device held to profile {held!r}; "
                                          f"lift the hold first (PUT /api/devices/<id>/profile)",
                                 "profile": held}, status_code=409)
        lcm = getattr(app.state, "lcm_engine", None)
        store = lcm.conversation_store if lcm is not None else None
        if store is None:
            return JSONResponse({"error": "no durable store — session profiles unavailable"}, status_code=503)
        try:
            body = await request.json()
        except Exception:
            return JSONResponse({"error": "invalid JSON body"}, status_code=400)
        raw = body.get("profile") if isinstance(body, dict) else None
        if raw is not None and not isinstance(raw, str):
            return JSONResponse({"error": "profile must be a string"}, status_code=400)
        name = (raw or "").strip()
        if name:
            if profile_state is None:
                return JSONResponse({"error": "profile store unavailable"}, status_code=503)
            if profile_state._store.get(name) is None:
                known = profile_state._store.names()
                return JSONResponse(
                    {"error": f"unknown profile {name!r}", "known": known}, status_code=400
                )
        store.set_session_profile(session_id, name)
        return {"ok": True, "session_id": session_id, "profile": name or None}

    # ── Media (#339, Phase 3b — Beacon B3) ──────────────────────────
    # Serve stored image bytes by reference: history carries image blocks
    # as {source_path, description} with the base64 dropped (Phase 3a);
    # this is the read-back. Confinement is the point of the route: a
    # source_path is history-supplied data, and history must not be able
    # to read arbitrary disk — the path must RESOLVE (symlinks and ..
    # included) under the image cache root, the same resolve-then-compare
    # doctrine as security/path_guard.py. 404 for an evicted file, so the
    # client falls back to the description placeholder — the same
    # degradation order as ImageBlock.rehydrate().
    @app.get("/api/media")
    async def get_media(path: str):
        from prometheus.gateway.media_cache import image_cache_dir
        from prometheus.gateway.image_prep import sniff_media_type

        root = image_cache_dir().resolve()
        try:
            resolved = Path(path).expanduser().resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            return JSONResponse(status_code=404,
                                content={"error": "no such media file"})
        if root != resolved and root not in resolved.parents:
            logger.warning(
                "media: refused path outside the image cache root: %r", path,
            )
            return JSONResponse(status_code=403, content={
                "error": "path is outside the media root"})
        if not resolved.is_file():
            return JSONResponse(status_code=404,
                                content={"error": "no such media file"})
        data = resolved.read_bytes()
        media_type = sniff_media_type(data) or "application/octet-stream"
        return Response(content=data, media_type=media_type)

    # ── Telemetry ───────────────────────────────────────────────────

    @app.get("/api/telemetry")
    async def get_telemetry():
        # `enabled` tells "switched off" apart from "nothing recorded yet":
        # both used to be the same row of zeros.
        if not telemetry:
            from prometheus.telemetry.tracker import telemetry_is_off
            return {"total_calls": 0, "overall_success_rate": 0, "tools": {},
                    "enabled": not telemetry_is_off()}
        return {**telemetry.report(), "enabled": True}

    # ── Background tasks ─────────────────────────────────────────────────
    # The tasks table has been durable since June and NOTHING has ever served it. The task_*
    # WS frames are fan-out only and are not persisted to signal_events either, so a client that
    # was not running when a task started and finished has no way to learn it happened — which is
    # precisely the "what was it doing while I was away" question the surface exists to answer.

    def _task_dict(rec: Any) -> dict:
        """One task as the wire sees it. Timestamps stay epoch seconds (the tasks table's own
        convention); the client formats. `duration_s` is derived here because started/ended are
        nullable in four different combinations and every client would redo that arithmetic."""
        started = getattr(rec, "started_at", None)
        ended = getattr(rec, "ended_at", None)
        status = getattr(rec, "status", "")
        duration = None
        if started:
            duration = round((ended if ended else time.time()) - started, 1)
        return {
            "id": getattr(rec, "id", ""),
            "type": getattr(rec, "type", ""),
            "status": status,
            "description": getattr(rec, "description", "") or "",
            "command": getattr(rec, "command", None),
            "cwd": getattr(rec, "cwd", "") or "",
            "session_id": getattr(rec, "session_id", None),
            "created_at": getattr(rec, "created_at", None),
            "started_at": started,
            "ended_at": ended,
            # Live tasks report elapsed-so-far; finished ones report how long they took. The
            # field means the same thing either way, which is why `running` is worth knowing.
            "duration_s": duration,
            "running": status in ("running", "pending"),
            "return_code": getattr(rec, "return_code", None),
            "error": getattr(rec, "error", None),
            "on_complete": getattr(rec, "on_complete", "notify"),
        }

    @app.get("/api/tasks")
    async def list_tasks(status: str | None = None, limit: int = 50):
        """Background tasks, newest first. `?status=running` is the cockpit's live list.

        Returns `{tasks, counts}`: `counts` is the full status histogram REGARDLESS of the filter,
        so a client showing "running: 0" can also say how many finished today rather than
        rendering an empty list that looks like a broken feature.
        """
        from prometheus.tasks.manager import get_task_manager

        mgr = get_task_manager()
        if mgr is None:
            return {"tasks": [], "counts": {}}
        try:
            everything = mgr.list_tasks()
        except Exception:
            return {"tasks": [], "counts": {}}

        counts: dict[str, int] = {}
        for rec in everything:
            key = getattr(rec, "status", "") or "unknown"
            counts[key] = counts.get(key, 0) + 1

        rows = [r for r in everything if status is None or getattr(r, "status", "") == status]
        rows.sort(key=lambda r: (getattr(r, "created_at", 0) or 0), reverse=True)
        capped = max(1, min(int(limit), 200))
        return {"tasks": [_task_dict(r) for r in rows[:capped]], "counts": counts}

    @app.get("/api/tasks/{task_id}")
    async def get_task(task_id: str, tail: int = 4000):
        """One task plus the tail of its output.

        The output tail is the reason this route is separate from the list: a cockpit that shows
        WHICH task is running without showing what it is saying answers half the question.
        """
        from prometheus.tasks.manager import get_task_manager

        mgr = get_task_manager()
        if mgr is None:
            return JSONResponse(status_code=503, content={"error": "task manager not wired"})
        rec = mgr.get_task(task_id)
        if rec is None:
            return JSONResponse(status_code=404, content={"error": f"no such task: {task_id}"})
        out = ""
        try:
            out = mgr.read_task_output(task_id, max_bytes=max(0, min(int(tail), 64_000)))
        except Exception as exc:
            # An unreadable output file is a FACT about the task, not a reason to 500 the row.
            out = f"[output unavailable: {exc}]"
        return {**_task_dict(rec), "output": out}

    @app.post("/api/tasks/{task_id}/stop")
    async def stop_task(task_id: str):
        """Stop a running task. Returns the task as it stands AFTER the stop.

        Stopping an already-finished task is not an error — it is a no-op with the terminal record
        returned, because the alternative is a client that must race the task to know whether its
        own button was allowed to be pressed.
        """
        from prometheus.tasks.manager import get_task_manager

        mgr = get_task_manager()
        if mgr is None:
            return JSONResponse(status_code=503, content={"error": "task manager not wired"})
        if mgr.get_task(task_id) is None:
            return JSONResponse(status_code=404, content={"error": f"no such task: {task_id}"})
        try:
            rec = await mgr.stop_task(task_id)
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        return _task_dict(rec)

    @app.get("/api/usage")
    async def get_usage(days: int | None = None):
        """Token usage and cost per model — Beacon's usage view.

        Reads ``subsystem_runs`` (where the token counts actually live; ``tool_calls`` has no
        token columns) and applies pricing at READ time, so a corrected price table fixes history
        instead of only affecting new rows.

        THE CONTRACT THAT MATTERS: ``cost_usd`` is ``null`` for anything not metered — never
        ``0.0``. The two are different facts and rendering them the same way is how 89M tokens on
        a flat plan looked like $0.00 of usage for months. Only ``billing == "metered"`` carries a
        dollar figure; everything else carries the REASON it does not.

        ``coverage`` exists so a client can say what share of tokens the dollar total actually
        accounts for. A cost headline that silently covers 12% of the traffic is worse than no
        headline.

        ``cached_input_tokens`` follows the same rule as ``cost_usd``: ``null`` when no row recorded
        a cache count ("not recorded"), a number only when some did, with ``cache_reported_runs``
        saying how many of ``runs`` that is. A recorded 0 is a cold cache and stays 0.

        BILLING IS A PROPERTY OF WHEN, NOT OF WHICH MODEL (#284). Pricing is still applied at
        read time — a corrected price should fix history. Billing MODE is not, because it is not
        a correction, it is a different fact: these tokens were paid for under the arrangement
        that was live when they were spent. Resolving it from the CURRENT ``base_url`` made the
        running configuration the historical record, so repointing one env var silently
        reclassified 280M already-spent tokens from ``subscription`` to ``unknown``, months after
        the fact, for rows nobody touched.

        So each row now carries a ``billing_mode`` stamped when the call was made, and this
        route PREFERS the stamp. Read-time classification survives only as the fallback for
        unstamped rows, and says so. The HOST that produced the stamp is not stored and is not
        returned here — the conventions keep real infrastructure identifiers out of anything
        that persists, and this response is cached and screenshotted like any other.

        ``billing_source`` per model, weakest-wins (the rule #450's latency source uses):
          - ``recorded``   — stamped by the writer, at the moment of the call
          - ``backfilled`` — stamped by the one-shot migration from a dated configuration
          - ``inferred``   — not stamped; classified just now, from config that describes TODAY

        ONE ROW PER MODEL, ALWAYS. A model whose tokens were not all paid for the same way
        reports ``billing: "mixed"`` and carries the split in ``billing_breakdown``. Splitting
        ``models`` into one row per billing period would change a shape every existing client
        renders, and it would do it on the day a plan lapses — the worst day to hand a client a
        shape it has never seen. ``billing_breakdown`` is additive: a client that ignores it is
        exactly as correct as it was before, and a client that reads it gets the whole truth.

        PROVIDER AND PLAN, ALSO STAMPED AT CALL TIME. Each ``billing_breakdown`` segment is one
        (billing mode, provider, plan) group and carries ``provider`` (the ``services[].id`` of
        ``/api/providers/keys``, or the registry name of a provider no preset builds, such as
        ``llama_cpp``) and ``plan`` (a ``providers/plans.py`` plan id, ``custom`` or
        ``workspace``). Both are ``null`` on rows written before they were recorded, and ``plan``
        is ``null`` on a provider without plans. Never a host. The model row keeps ONE ROW PER
        MODEL and carries the same two fields, summarised over its STAMPED segments (provider
        recorded): the value when they agree, ``"mixed"`` when they differ, ``null`` when none is
        stamped. Unstamped (older) segments are left out of that summary but keep ``null``.
        Nothing is re-derived from today's configuration: a plan changed later does not move a
        row that was spent under the old one.
        """
        from datetime import datetime, timezone

        from prometheus.telemetry.cost import billing_for, price_for
        from prometheus.telemetry.tracker import get_telemetry_handle

        tel = get_telemetry_handle()
        if tel is None:
            return {"tracking_since": None, "totals": {}, "models": [], "daily": [], "coverage": {}}

        capped_days = None if days is None else max(1, min(int(days), 365))
        raw = tel.usage_rollup(days=capped_days)

        # model -> resolved base_url, from the CURRENT provider configuration. This is what makes
        # "subscription" an evidenced answer rather than a guess: the Token Plan is identified by
        # the host the box is actually pointed at, not by the model's name.
        base_urls: dict[str, str] = {}
        try:
            from prometheus.providers.registry import CLOUD_DEFAULTS, _resolve_base_url

            for name, spec in CLOUD_DEFAULTS.items():
                # _resolve_base_url takes the PROVIDER's config block, not the app config —
                # it reads config["base_url"] directly. Passing the whole app dict looked right
                # and worked on this box only because the URL happens to come from the
                # environment there; a base_url set in yaml would have silently missed.
                prov_cfg = (config.get("providers", {}) or {}).get(name, {}) or {}
                model_name = prov_cfg.get("model") or spec.get("model")
                if not model_name:
                    continue
                try:
                    base_urls[str(model_name)] = _resolve_base_url(prov_cfg, name)
                except Exception:
                    continue
        except Exception:
            pass  # classification degrades to name-only; never break the route over it

        def iso(ts: float | None) -> str | None:
            if not ts:
                return None
            return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        # billing rows for this window, indexed by model. Each is one
        # (model, recorded mode) group; a NULL mode means the row was never
        # stamped and must be classified now, at read time.
        by_model: dict[str, list[dict]] = {}
        for b in raw.get("billing", []):
            by_model.setdefault(b["model"], []).append(b)

        boundary = raw.get("billing_recorded_since")

        # Weakest-wins, exactly as #450's latency source does it: an aggregate
        # that mixed provenances has already mixed them by the time anyone
        # reads it, so reporting the strongest present would overstate it.
        _SOURCE_RANK = {"inferred": 0, "backfilled": 1, "recorded": 2}

        def _source_of(row: dict) -> str:
            if not row.get("billing_mode"):
                return "inferred"
            if boundary is None:
                # No boundary recorded: stamped, but we cannot say by whom.
                return "backfilled"
            first = row.get("first_seen") or 0.0
            return "recorded" if first >= boundary else "backfilled"

        # The shared lookup — not a third copy of the prefix rule (#533).
        _price_for = price_for

        def _cost_of(name: str, inp: int, out: int) -> float | None:
            price = _price_for(name)
            if price is None:
                return None
            return (inp * price[0] + out * price[1]) / 1_000_000

        def _row_provider_plan(breakdown: list[dict]) -> tuple[str | None, str | None]:
            # A model row's provider / plan, from its STAMPED segments only (provider recorded):
            # the value when they agree, "mixed" when they differ, null when none is stamped.
            # Rows written before the fields existed are left out of the summary, or nearly
            # every model would read "mixed" for weeks after an upgrade; their segments still
            # say null. Within stamped segments a null plan is a real "no plan" and counts.
            stamped = [b for b in breakdown if b["provider"] is not None]
            if not stamped:
                return None, None
            providers = {b["provider"] for b in stamped}
            plans = {b["plan"] for b in stamped}
            return (providers.pop() if len(providers) == 1 else "mixed",
                    plans.pop() if len(plans) == 1 else "mixed")

        models: list[dict] = []
        coverage: dict[str, dict] = {}
        total_cost = 0.0
        # cached_input_tokens: None until some model reports a recorded count —
        # "not recorded" is not "0 cached" (usage_rollup, WP-X.21 T6).
        totals: dict[str, Any] = {"input_tokens": 0, "output_tokens": 0,
                                  "cached_input_tokens": None, "cache_reported_runs": 0, "runs": 0}

        for m in raw["models"]:
            name = m["model"]
            rows = by_model.get(name) or [{
                "billing_mode": None,
                "runs": m["runs"], "input_tokens": m["input_tokens"],
                "output_tokens": m["output_tokens"], "first_seen": m["first_seen"],
                "provider": None, "plan": None,
            }]

            breakdown: list[dict] = []
            modes_present: set[str] = set()
            sources_present: set[str] = set()
            model_cost: float | None = None

            for row in rows:
                source = _source_of(row)
                if row.get("billing_mode"):
                    mode = row["billing_mode"]
                    reason = "recorded when the call was made"
                else:
                    # No stamp: today's configuration is the only thing left to
                    # ask, and the answer describes NOW, not when this was spent.
                    mode, reason = billing_for(name, base_urls.get(name))
                    reason = f"{reason} — inferred from current config, not recorded"
                modes_present.add(mode)
                sources_present.add(source)
                seg_cost = (
                    _cost_of(name, row["input_tokens"], row["output_tokens"])
                    if mode == "metered" else None
                )
                if seg_cost is not None:
                    model_cost = (model_cost or 0.0) + seg_cost
                breakdown.append({
                    "billing": mode,
                    "billing_source": source,
                    "billing_reason": reason,
                    "runs": row["runs"],
                    "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"],
                    "cost_usd": None if seg_cost is None else round(seg_cost, 4),
                    # Stamped at call time; null = not recorded. Ids, never a host.
                    "provider": row.get("provider"),
                    "plan": row.get("plan"),
                })
                bucket = coverage.setdefault(
                    mode, {"models": 0, "input_tokens": 0, "output_tokens": 0}
                )
                bucket["input_tokens"] += row["input_tokens"]
                bucket["output_tokens"] += row["output_tokens"]

            # ONE ROW PER MODEL, always. A model whose tokens were not all paid
            # for the same way reports "mixed" and carries the split in
            # `billing_breakdown` — splitting `models` into two rows would
            # change a shape every existing client renders, on the day a plan
            # lapses, which is the worst possible day to change it.
            mode = modes_present.pop() if len(modes_present) == 1 else "mixed"
            source = min(sources_present, key=lambda x: _SOURCE_RANK.get(x, 0))
            if mode == "mixed":
                # Billing periods, not segments: a segment is now also split by provider and plan.
                periods = sorted({b["billing"] for b in breakdown})
                reason = f"{len(periods)} billing periods: " + ", ".join(periods)
            else:
                reason = breakdown[0]["billing_reason"]

            if model_cost is not None:
                total_cost += model_cost
            row_provider, row_plan = _row_provider_plan(breakdown)
            models.append({
                **m,
                "billing": mode,
                "billing_source": source,
                "billing_reason": reason,
                # null, NOT 0.0 — see the docstring. A client rendering this as $0.00 is a bug.
                "cost_usd": None if model_cost is None else round(model_cost, 4),
                "provider": row_provider,
                "plan": row_plan,
                "billing_breakdown": breakdown,
                "first_seen": iso(m["first_seen"]),
                "last_seen": iso(m["last_seen"]),
            })
            for k in ("input_tokens", "output_tokens", "cache_reported_runs", "runs"):
                totals[k] += m[k]
            if m["cached_input_tokens"] is not None:
                totals["cached_input_tokens"] = (totals["cached_input_tokens"] or 0) + m["cached_input_tokens"]

        for mode_name, bucket in coverage.items():
            bucket["models"] = sum(
                1 for mm in models
                if mm["billing"] == mode_name
                or any(b["billing"] == mode_name for b in mm["billing_breakdown"])
            )

        metered_in = coverage.get("metered", {}).get("input_tokens", 0)
        return {
            "tracking_since": iso(raw["tracking_since"]),
            "window_days": raw["window_days"],
            "totals": {
                **totals,
                "cost_usd": round(total_cost, 4),
                # What share of the tokens the dollar figure above actually covers.
                "cost_covers_input_tokens": metered_in,
                "cost_covers_share": (round(metered_in / totals["input_tokens"], 4) if totals["input_tokens"] else 0),
            },
            "coverage": coverage,
            "models": models,
            "daily": raw["daily"],
        }

    @app.get("/api/tools/recent")
    async def get_tools_recent(limit: int = 100, tool: str | None = None):
        """Per-call tail from `tool_calls` — hydrates Beacon's Tool Feed.

        `/api/telemetry` reports the lifetime AGGREGATE of this same table
        (total_calls, success rate, per-tool rollup). The live tool_call_*
        WS frames are never persisted, so before this route a client could
        show the 7k-call headline but not a single call behind it.

        Query params:
          - limit (int, default 100, capped to 500): max rows.
          - tool (str, optional): single tool_name filter.
        """
        from prometheus.telemetry.tracker import get_telemetry_handle

        tel = get_telemetry_handle()
        if tel is None:
            return []
        capped_limit = max(1, min(int(limit), 500))
        return tel.recent_tool_calls(limit=capped_limit, tool_name=tool)

    @app.get("/api/pairs")
    async def get_pairs():
        """Repair-pair flywheel stats (training_pairs in training.db)."""
        try:
            from prometheus.learning.pair_capture import PairStore, get_store

            store = get_store() or PairStore()
            return store.stats()
        except Exception as exc:
            return {"total": 0, "error": str(exc)}

    # ── Config (sanitized) ──────────────────────────────────────────

    @app.get("/api/config")
    async def get_config():
        import yaml
        sanitized = _sanitize_config(config)
        return {
            "raw_yaml": yaml.dump(sanitized, default_flow_style=False, sort_keys=False),
            "parsed": sanitized,
        }

    # ── Skills ──────────────────────────────────────────────────────

    @app.get("/api/skills")
    async def get_skills():
        if not skill_registry:
            return []
        return [
            {"name": s.name, "description": s.description, "source": s.source}
            for s in skill_registry.list_skills()
        ]

    # ── Packs (FOUNDATION Part 2) ───────────────────────────────────
    # Read-only discovery: what packs the daemon found at boot, loaded or
    # refused (with the refusal reason), plus their panel DECLARATIONS —
    # Beacon renders availability from this; nothing here executes pack
    # content. `wired: false` = the pack loader never ran this boot (the
    # bare `web` entrypoint), honestly distinct from "no packs installed".
    @app.get("/api/packs")
    async def get_packs():
        from prometheus.packs.loader import PACK_API_CURRENT, get_pack_registry

        reg = get_pack_registry()
        if reg is None:
            return {"wired": False, "pack_api": PACK_API_CURRENT, "packs": []}
        return {
            "wired": True,
            "pack_api": PACK_API_CURRENT,
            "packs": reg.to_status(),
        }

    # ── MCP servers (#332 — Beacon Connectors, FOUNDATION 2.3a) ─────
    # Management surface over the two server sources: the operator's yaml
    # map (read-only here — the daemon never writes prometheus.yaml; the
    # grant-writer incident is the standing reason) and the REST-managed
    # store (mcp/store.py). Secrets follow the provider-keys stance:
    # env VALUES are write-only, readers get names + nothing.

    def _mcp_registry() -> Any | None:
        bridge = getattr(app.state, "ws_bridge", None)
        ctx = getattr(bridge, "loop_context", None)
        return getattr(ctx, "tool_registry", None)

    def _mcp_yaml_servers() -> dict:
        servers = config.get("mcp_servers") or {}
        return servers if isinstance(servers, dict) else {}

    def _mcp_store():
        from prometheus.mcp.store import McpServerStore
        return McpServerStore()

    # ── the door on the MCP write surface ───────────────────────────────
    #
    # POST/PATCH/DELETE here end in StdioServerParameters(command=..., args=...)
    # — a process spawned as the daemon user (mcp/runtime.py _connect_stdio).
    # That is not a defect of this route; it is what an MCP stdio server IS.
    # What WAS a defect: any valid bearer reached it, including a device token,
    # and an operator had no way to switch the surface off.
    #
    # Two controls, and note which question each answers:
    #
    #   WHO      the global token only. A device token is the wrong credential
    #            for spawning a process, exactly as it is the wrong credential
    #            for minting another device (POST /api/devices, above, for the
    #            same reason in the same words: a stolen phone must not be able
    #            to escalate). 401 rather than 403 — wrong credential, not
    #            insufficient one.
    #   WHETHER  `mcp.rest_management`. An operator who manages MCP servers in
    #            prometheus.yaml has no use for the write surface at all and
    #            can now say so. GET is unaffected either way: it lists what is
    #            configured and has redacted env VALUES since #332.
    #
    # Reading is deliberately NOT narrowed to the global token. It exposes no
    # credential (McpServerStore.public_view), and a phone that can see which
    # connectors are live while being unable to change them is the split that
    # makes the read surface worth keeping.
    _MCP_STDIO_KEYS = frozenset({"command", "args", "cwd", "workingDirectory", "env"})
    _MCP_REMOTE_TRANSPORTS = frozenset({"streamable-http", "sse"})

    class _McpOwnerScopeError(PermissionError):
        """Raised inside store guards when an owner device hits a global-only server."""

        def __init__(self, response: JSONResponse) -> None:
            super().__init__("owner scope denied")
            self.response = response

    def _is_owner_device_request(request: "Request") -> bool:
        """True iff this request is authenticated as a non-global owner device."""
        if not _api_token:
            return False
        identity = getattr(request.state, "device_identity", None)
        return identity is not None and not identity.is_global and bool(identity.owner)

    def _is_remote_https_mcp_definition(definition: Any) -> bool:
        """True iff *definition* is strictly a public remote HTTPS URL server (no local process, no plain HTTP, no LAN/loopback/metadata)."""
        from prometheus.mcp.oauth import McpOAuthError, validate_oauth_url

        if not isinstance(definition, dict):
            return False
        if any(k in definition for k in _MCP_STDIO_KEYS):
            return False
        transport = definition.get("transport")
        if transport is not None and (
            not isinstance(transport, str)
            or transport.lower() not in _MCP_REMOTE_TRANSPORTS
        ):
            return False
        url = definition.get("url")
        if not isinstance(url, str) or not url:
            return False
        try:
            validate_oauth_url(url, label="MCP server URL", resolve_dns=False)
        except McpOAuthError:
            return False
        return True

    def _mcp_write_scope(request: "Request") -> str:
        """What MCP writes this request's identity is allowed to perform."""
        mcp_cfg = config.get("mcp") or {}
        if isinstance(mcp_cfg, dict) and not mcp_cfg.get("rest_management", True):
            return "none"
        if not _api_token:
            return "all"
        identity = getattr(request.state, "device_identity", None)
        if identity is None:
            return "none"
        if identity.is_global:
            return "all"
        if identity.owner:
            return "remote_https"
        return "none"

    def _mcp_write_allowed(
        request: "Request", *, remote_https: bool = False
    ) -> JSONResponse | None:
        """None when this request may change the MCP server set; else the 4xx.

        Local stdio servers (which spawn a host process) and plain-HTTP URL
        servers require the global token. An owner device (e.g. Beacon paired
        as owner on this Mac) may manage remote HTTPS URL servers only, since
        connecting to a remote HTTPS MCP endpoint does not spawn a process on
        this host. Scoped (non-owner) devices remain denied on every MCP write.
        """
        mcp_cfg = config.get("mcp") or {}
        if isinstance(mcp_cfg, dict) and not mcp_cfg.get("rest_management", True):
            return JSONResponse(status_code=403, content={
                "error": "MCP server management over REST is disabled "
                         "(mcp.rest_management: false) — define servers in "
                         "prometheus.yaml under mcp_servers"})
        if not _api_token:
            return None
        identity = getattr(request.state, "device_identity", None)
        if identity is None:
            return JSONResponse(status_code=401, content={
                "error": "defining an MCP server starts a process on this "
                         "host; that requires the global token, not a device "
                         "token"})
        if identity.is_global:
            return None
        if remote_https and identity.owner:
            return None
        if identity.owner:
            return JSONResponse(status_code=401, content={
                "error": "defining a local or plain-HTTP MCP server starts a "
                         "process or sends plaintext traffic on this host; "
                         "that requires the global token, not a device token"})
        return JSONResponse(status_code=401, content={
            "error": "defining an MCP server starts a process on this "
                     "host; that requires the global token, not a device "
                     "token"})

    def _mcp_audit_spawn(request: "Request", name: str, definition: dict,
                         outcome: str) -> None:
        """Record a REST-defined process launch in the SECURITY trail.

        Before this the only record was an app-log ``logger.info``, so the one
        surface built to answer "what was allowed to run, and on whose
        authority" did not know this route existed.

        ⚠ ``env`` AND ``headers`` VALUES ARE NEVER PASSED HERE, and that is
        load-bearing rather than tidy. ``env`` is where an MCP server's own
        API keys live and ``headers`` is where an http/sse server's bearer
        lives, and the audit trail is read back into model context by
        ``audit_query``. Sending credentials into that sink would create the
        leak this record exists to make visible. Only the NAMES go in — the
        same public_view stance the GET side takes.
        """
        try:
            from prometheus.permissions.audit import AuditDecision, AuditLogger
            from prometheus.config.paths import get_data_dir

            identity = getattr(request.state, "device_identity", None)
            raw_url = definition.get("url")
            audit_url = raw_url.split("?", 1)[0] if isinstance(raw_url, str) else None
            AuditLogger(get_data_dir()).log(
                tool_name="mcp.rest_define_server",
                decision=AuditDecision.ALLOW,
                trust_level=0,
                reason=f"MCP server {name!r} defined over REST → {outcome}",
                tool_input={
                    "name": name,
                    "command": definition.get("command"),
                    "args": definition.get("args"),
                    "cwd": definition.get("cwd")
                           or definition.get("workingDirectory"),
                    "url": audit_url,
                    "env_names": sorted(definition.get("env") or {}),
                    "header_names": sorted(definition.get("headers") or {}),
                    "is_global": bool(getattr(identity, "is_global", False)),
                    "is_owner": bool(getattr(identity, "owner", False)),
                },
                user_id=getattr(identity, "id", None) or "global-token",
            )
        except Exception:  # noqa: BLE001 — an audit sink must not fail the route
            logger.warning("MCP REST: could not write the security audit row "
                           "for %r", name, exc_info=True)

    def _mcp_oauth_manager():
        from prometheus.mcp.oauth import McpOAuthManager, McpOAuthStore

        runtime = getattr(app.state, "mcp_runtime", None)
        mgr = getattr(app.state, "mcp_oauth_manager", None) or (
            getattr(runtime, "_oauth_manager", None) if runtime is not None else None
        )
        if mgr is None:
            mgr = McpOAuthManager(McpOAuthStore())
        app.state.mcp_oauth_manager = mgr
        if runtime is not None:
            runtime._oauth_manager = mgr
        return mgr

    def _mcp_audit_oauth(request: "Request", action: str, name: str, outcome: str) -> None:
        try:
            from prometheus.permissions.audit import AuditDecision, AuditLogger
            from prometheus.config.paths import get_data_dir

            identity = getattr(request.state, "device_identity", None)
            AuditLogger(get_data_dir()).log(
                tool_name=f"mcp.oauth_{action}",
                decision=AuditDecision.ALLOW,
                trust_level=0,
                reason=f"MCP OAuth {action} for {name!r} → {outcome}",
                tool_input={
                    "name": name,
                    "action": action,
                    "is_global": bool(getattr(identity, "is_global", False)),
                    "is_owner": bool(getattr(identity, "owner", False)),
                },
                user_id=getattr(identity, "id", None) or "global-token",
            )
        except Exception:  # noqa: BLE001 — an audit sink must not fail the route
            logger.warning("MCP OAuth: could not write audit row for %r", name, exc_info=True)

    async def _mcp_server_card(name: str, definition: dict, source: str,
                               *, probe: bool = False) -> dict:
        from prometheus.mcp.store import McpServerStore

        runtime = getattr(app.state, "mcp_runtime", None)
        card: dict[str, Any] = {
            "name": name,
            "source": source,  # "config" (yaml, read-only) | "store"
            "enabled": bool(definition.get("enabled", True)),
            **McpServerStore.public_view(
                {k: v for k, v in definition.items() if k != "enabled"}
            ),
            "oauth": _mcp_oauth_manager().store.public_status(name),
        }
        if runtime is None:
            # Honest absence: the runtime was never constructed this boot
            # (no servers configured at start) — not a health verdict.
            card["health"] = {"state": "not_running",
                              "detail": "MCP runtime not constructed this boot"}
            card["tools"] = []
            return card
        status = next(
            (s for s in runtime.list_statuses() if s.name == name), None
        )
        if probe and status is not None and status.state == "connected":
            # A PROBED answer, not a config echo — a dead subprocess must
            # read unhealthy on the card, never as an empty success.
            await runtime.probe(name)
            status = next(
                (s for s in runtime.list_statuses() if s.name == name), status
            )
        card["health"] = (
            {"state": status.state, "transport": status.transport,
             "detail": status.detail}
            if status is not None else {"state": "unknown", "detail": ""}
        )
        card["tools"] = [
            {"tool_name": t.tool_name, "description": t.description,
             "read_only_hint": t.read_only_hint,
             # The registry name, as registered — not rebuilt from tool_name,
             # which build_safe_tool_name sanitises and may suffix. One
             # property, shared with the mcp_status tool, which carried the
             # concatenation bug #372 fixed here until 2026-09-18.
             "registered_as": t.registry_name}
            for t in runtime.list_tools() if t.server_name == name
        ]
        return card

    def _mcp_all_definitions() -> list[tuple[str, dict, str]]:
        out: list[tuple[str, dict, str]] = []
        yaml_servers = _mcp_yaml_servers()
        for name, definition in yaml_servers.items():
            if isinstance(definition, dict):
                out.append((name, definition, "config"))
        for name, definition in _mcp_store().load().items():
            if name not in yaml_servers:
                out.append((name, definition, "store"))
        return out

    class _GrammarRefreshError(RuntimeError):
        """The tool registry changed and the model's grammar did not follow.

        #370: the GBNF grammar is generated from the registry at boot (and
        after SENTINEL registers its tools). A tool the registry holds but
        the grammar cannot produce is invisible to a local model under
        `auto` and kills a forced turn ("only_tool=… is not among the
        provided tool schemas") — while the REST surface reports
        `applies: live`. So a refresh that fails is a 500, never a 200
        with a stale grammar behind it.
        """

    def _notify_tools_changed(what: str) -> None:
        hook = getattr(app.state, "on_tools_changed", None)
        if hook is None:
            return  # no daemon grammar (tests, cloud-only, or grammar off)
        try:
            hook()
        except Exception as exc:
            logger.error(
                "MCP REST: tool registry changed (%s) but the grammar "
                "refresh FAILED — %s", what, exc, exc_info=True,
            )
            raise _GrammarRefreshError(f"{what}: grammar refresh failed: {exc}") from exc

    async def _mcp_apply_live(name: str, definition: dict | None) -> str:
        """Drive the live runtime toward the stored state. Returns the
        'applies' verdict for the response: 'live' or a stated reason it
        is not — never a silent success for a change that changed nothing.
        ``definition=None`` means remove/disable.

        Raises ``_GrammarRefreshError`` when tools changed but the model's
        grammar could not be regenerated; on the register side the tools
        are unregistered again first, so the registry never advertises a
        tool the grammar cannot produce."""
        from prometheus.mcp.adapter import register_server_tools, unregister_tools

        runtime = getattr(app.state, "mcp_runtime", None)
        registry = _mcp_registry()
        if runtime is None or registry is None:
            return ("next daemon restart — the MCP runtime is not "
                    "constructed this boot")
        names = getattr(runtime, "registered_tool_names", {}) or {}
        removed = unregister_tools(registry, names.pop(name, []))
        if removed:
            logger.info("MCP REST: unregistered %d tool(s) for %r", removed, name)
            # A removed tool must leave the grammar too, or the model can
            # still emit a call the registry will refuse as unknown.
            _notify_tools_changed(f"unregistered {removed} tool(s) for {name!r}")
        if definition is None:
            await runtime.disconnect_server(name, forget=True)
            return "live"
        await runtime.disconnect_server(name)
        entry = await runtime.connect_server(
            name, {k: v for k, v in definition.items() if k != "enabled"}
        )
        if entry is None:
            return "stored, but the server failed to connect — see health"
        registered = register_server_tools(registry, runtime, name)
        try:
            _notify_tools_changed(f"registered {len(registered)} tool(s) for {name!r}")
        except _GrammarRefreshError:
            # Registered-but-unproducible is the exact state this guards
            # against: roll the registration back and let the 500 say why.
            unregister_tools(registry, registered)
            names.pop(name, None)
            raise
        logger.info("MCP REST: %r connected, %d tool(s) registered, grammar refreshed",
                 name, len(registered))
        return "live"

    def _grammar_refresh_failed(exc: _GrammarRefreshError) -> JSONResponse:
        return JSONResponse(status_code=500, content={
            "error": "grammar_refresh_failed",
            "detail": str(exc),
            "applies": "not live — the change was rolled back from the "
                       "registry so the model is never offered a tool its "
                       "grammar cannot produce; the stored definition is kept",
        })

    @app.get("/api/mcp/servers")
    async def get_mcp_servers(request: Request):
        cards = [
            await _mcp_server_card(name, definition, source, probe=True)
            for name, definition, source in _mcp_all_definitions()
        ]
        return {
            "wired": getattr(app.state, "mcp_runtime", None) is not None,
            "write_scope": _mcp_write_scope(request),
            "servers": cards,
        }

    @app.post("/api/mcp/servers")
    async def post_mcp_server(body: dict, request: Request):
        from prometheus.mcp.store import McpStoreError

        name = body.get("name")
        definition = {k: v for k, v in body.items() if k != "name"}
        owner_remote_ok = (
            _is_remote_https_mcp_definition(definition)
            and definition.get("ssrf_guard", True) is True
        )
        if (err := _mcp_write_allowed(request, remote_https=owner_remote_ok)) is not None:
            return err
        if _is_owner_device_request(request):
            definition["ssrf_guard"] = True
        if not isinstance(name, str) or not name:
            return JSONResponse(status_code=400,
                                content={"error": "body needs a server name"})
        if name in _mcp_yaml_servers():
            return JSONResponse(status_code=409, content={
                "error": f"{name!r} is config-managed (prometheus.yaml) — "
                         "edit it there"})
        if name in _mcp_store().load():
            return JSONResponse(status_code=409, content={
                "error": f"{name!r} already exists — PATCH it instead"})
        try:
            _mcp_store().upsert(name, definition)
        except McpStoreError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        applies = "live"
        if definition.get("enabled", True):
            try:
                applies = await _mcp_apply_live(name, definition)
            except _GrammarRefreshError as exc:
                return _grammar_refresh_failed(exc)
        _mcp_audit_spawn(request, name, definition, applies)
        card = await _mcp_server_card(
            name, definition, "store", probe=False
        )
        return {"ok": True, "applies": applies, "server": card}

    @app.patch("/api/mcp/servers/{name}")
    async def patch_mcp_server(name: str, body: dict, request: Request):
        from prometheus.mcp.store import McpStoreError

        if (err := _mcp_write_allowed(request, remote_https=True)) is not None:
            return err
        if name in _mcp_yaml_servers():
            return JSONResponse(status_code=409, content={
                "error": f"{name!r} is config-managed (prometheus.yaml) — "
                         "edit it there"})
        is_owner_only = _is_owner_device_request(request)
        if is_owner_only and "ssrf_guard" in body and body["ssrf_guard"] is not True:
            err = _mcp_write_allowed(request, remote_https=False)
            assert err is not None
            return err
        patch_body = {**body, "ssrf_guard": True} if is_owner_only else dict(body)
        prev_holder: list[dict] = []

        def _patch_guard(prev: dict, merged: dict) -> None:
            prev_holder.append(prev)
            allow_remote = (
                _is_remote_https_mcp_definition(prev)
                and not any(k in body for k in _MCP_STDIO_KEYS)
                and _is_remote_https_mcp_definition(merged)
            )
            if (err := _mcp_write_allowed(request, remote_https=allow_remote)) is not None:
                raise _McpOwnerScopeError(err)

        try:
            merged = _mcp_store().patch(name, patch_body, guard=_patch_guard)
        except _McpOwnerScopeError as exc:
            return exc.response
        except KeyError:
            return JSONResponse(status_code=404,
                                content={"error": f"unknown server {name!r}"})
        except McpStoreError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        prev_def = prev_holder[0] if prev_holder else None
        # Revoke OAuth tokens + pending PKCE flows whenever the server's URL changes (or ceases to be HTTP)
        # so stored tokens bound to the old origin can never be sent to a different endpoint.
        if prev_def is not None and prev_def.get("url") != merged.get("url"):
            _mcp_oauth_manager().revoke(name)
        try:
            if merged.get("enabled", True):
                applies = await _mcp_apply_live(name, merged)
            else:
                applies = await _mcp_apply_live(name, None)
        except _GrammarRefreshError as exc:
            return _grammar_refresh_failed(exc)
        if not merged.get("enabled", True):
            # Disable keeps the stored definition; only the live half goes.
            if applies == "live":
                runtime = getattr(app.state, "mcp_runtime", None)
                if runtime is not None:
                    # disconnect_server(forget=True) above dropped status;
                    # record the deliberate state so the card says so.
                    from prometheus.mcp.types import McpConnectionStatus
                    runtime._statuses[name] = McpConnectionStatus(
                        name=name, state="disabled",
                    )
        if merged.get("enabled", True):
            _mcp_audit_spawn(request, name, merged, applies)
        card = await _mcp_server_card(name, merged, "store", probe=False)
        return {"ok": True, "applies": applies, "server": card}

    @app.delete("/api/mcp/servers/{name}")
    async def delete_mcp_server(name: str, request: Request):
        if (err := _mcp_write_allowed(request, remote_https=True)) is not None:
            return err
        if name in _mcp_yaml_servers():
            return JSONResponse(status_code=409, content={
                "error": f"{name!r} is config-managed (prometheus.yaml) — "
                         "edit it there"})

        def _delete_guard(prev: dict) -> None:
            if (err := _mcp_write_allowed(
                request, remote_https=_is_remote_https_mcp_definition(prev)
            )) is not None:
                raise _McpOwnerScopeError(err)

        try:
            deleted = _mcp_store().delete(name, guard=_delete_guard)
        except _McpOwnerScopeError as exc:
            return exc.response
        if not deleted:
            return JSONResponse(status_code=404,
                                content={"error": f"unknown server {name!r}"})
        await _mcp_oauth_manager().revoke_with_provider(name)
        try:
            applies = await _mcp_apply_live(name, None)
        except _GrammarRefreshError as exc:
            return _grammar_refresh_failed(exc)
        return {"ok": True, "applies": applies}

    def _mcp_find_definition(name: str) -> tuple[dict, str] | None:
        for n, definition, source in _mcp_all_definitions():
            if n == name:
                return definition, source
        return None

    @app.post("/api/mcp/servers/{name}/oauth/start")
    async def post_mcp_oauth_start(name: str, body: dict, request: Request):
        from prometheus.mcp.oauth import McpOAuthError

        if (err := _mcp_write_allowed(request, remote_https=True)) is not None:
            return err
        found = _mcp_find_definition(name)
        if found is None:
            return JSONResponse(status_code=404, content={"error": f"unknown server {name!r}"})
        definition, _source = found
        if (err := _mcp_write_allowed(
            request, remote_https=_is_remote_https_mcp_definition(definition)
        )) is not None:
            return err
        url = definition.get("url")
        if not isinstance(url, str) or not url:
            return JSONResponse(
                status_code=400,
                content={"error": f"{name!r} is not a remote HTTP MCP server; OAuth sign-in applies only to URL servers"},
            )
        redirect_uri = body.get("redirect_uri")
        if not isinstance(redirect_uri, str) or not redirect_uri:
            return JSONResponse(status_code=400, content={"error": "body needs redirect_uri"})
        raw_scopes = body.get("scopes")
        scopes = [s for s in raw_scopes if isinstance(s, str)] if isinstance(raw_scopes, list) else None
        raw_cid = body.get("client_id")
        if raw_cid is not None and not isinstance(raw_cid, str):
            return JSONResponse(status_code=400, content={"error": "client_id must be a string"})
        raw_csec = body.get("client_secret")
        if raw_csec is not None and not isinstance(raw_csec, str):
            return JSONResponse(status_code=400, content={"error": "client_secret must be a string"})
        try:
            started = await _mcp_oauth_manager().start(
                name,
                url,
                redirect_uri,
                scopes=scopes,
                client_id=raw_cid,
                client_secret=raw_csec,
            )
        except McpOAuthError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        _mcp_audit_oauth(request, "start", name, "authorize_url_issued")
        return {"ok": True, **started}

    @app.post("/api/mcp/servers/{name}/oauth/complete")
    async def post_mcp_oauth_complete(name: str, body: dict, request: Request):
        from prometheus.mcp.oauth import McpOAuthError

        if (err := _mcp_write_allowed(request, remote_https=True)) is not None:
            return err
        found = _mcp_find_definition(name)
        if found is None:
            return JSONResponse(status_code=404, content={"error": f"unknown server {name!r}"})
        definition, source = found
        if (err := _mcp_write_allowed(
            request, remote_https=_is_remote_https_mcp_definition(definition)
        )) is not None:
            return err
        code = body.get("code")
        state = body.get("state")
        if not isinstance(code, str) or not isinstance(state, str):
            return JSONResponse(status_code=400, content={"error": "body needs code and state"})
        try:
            oauth_status = await _mcp_oauth_manager().complete(name, code, state)
        except McpOAuthError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        applies = "live"
        if definition.get("enabled", True):
            try:
                applies = await _mcp_apply_live(name, definition)
            except _GrammarRefreshError as exc:
                return _grammar_refresh_failed(exc)
        _mcp_audit_oauth(request, "complete", name, applies)
        card = await _mcp_server_card(name, definition, source, probe=False)
        return {"ok": True, "applies": applies, "oauth": oauth_status, "server": card}

    @app.delete("/api/mcp/servers/{name}/oauth")
    async def delete_mcp_oauth(name: str, request: Request):
        if (err := _mcp_write_allowed(request, remote_https=True)) is not None:
            return err
        found = _mcp_find_definition(name)
        if found is None:
            return JSONResponse(status_code=404, content={"error": f"unknown server {name!r}"})
        definition, source = found
        if (err := _mcp_write_allowed(
            request, remote_https=_is_remote_https_mcp_definition(definition)
        )) is not None:
            return err
        rev = await _mcp_oauth_manager().revoke_with_provider(name)
        applies = "live"
        if definition.get("enabled", True):
            try:
                applies = await _mcp_apply_live(name, definition)
            except _GrammarRefreshError as exc:
                return _grammar_refresh_failed(exc)
        _mcp_audit_oauth(request, "revoke", name, applies)
        card = await _mcp_server_card(name, definition, source, probe=False)
        return {"ok": True, **rev, "applies": applies, "server": card}

    # ── Profiles ────────────────────────────────────────────────────

    @app.get("/api/profiles")
    async def get_profiles():
        if not profile_store:
            return []
        return [
            {
                "name": p.name,
                "description": p.description,
                "is_active": p.name == (
                    profile_state.name if profile_state is not None
                    else app.state.active_profile
                ),
            }
            for p in profile_store.list_profiles()
        ]

    @app.put("/api/profiles/active")
    async def set_active_profile(body: dict):
        """Switch the active profile — through the SAME holder the loop
        constructions resolve, so the switch reaches the next run on every
        surface. Before the holder existed this route set a cosmetic string
        that nothing downstream ever read."""
        name = body.get("name", "")
        if profile_state is not None:
            if profile_state.set(name) is None:
                return JSONResponse(status_code=404, content={"error": "profile not found"})
            app.state.active_profile = profile_state.name  # keep display in sync
            return {"ok": True, "profile": profile_state.name}
        if profile_store and profile_store.get(name):
            app.state.active_profile = name
            return {"ok": True, "profile": name}
        return JSONResponse(status_code=404, content={"error": "profile not found"})

    # ── Wiki Stats ──────────────────────────────────────────────────

    # ── Wiki read surface ────────────────────────────────────────────────
    # /api/wiki/stats has counted 317 pages for months without offering a way to read one, so
    # "what does the agent know about X" could only be asked by asking the agent. These routes
    # answer it directly.
    #
    # Confinement is DELEGATED, not reimplemented: DocumentsService is root-parameterised and
    # wraps ProcessSandbox, which resolves symlinks before testing containment (a "starts with"
    # check is the classic wrong answer here). Rooting a second instance at the wiki gives the
    # already-audited guard rather than a second hand-written one.
    #
    # READ-ONLY on purpose. The service can save and edit; none of that is wired. The wiki is
    # agent-authored, and a human editing it underneath the compiler is a different feature with
    # a different set of questions.

    _wiki_service_cache: dict[str, Any] = {}

    def _wiki_service():
        from prometheus.documents.service import DocumentsService

        root = str(get_wiki_root())
        if _wiki_service_cache.get("root") != root:
            _wiki_service_cache["root"] = root
            _wiki_service_cache["svc"] = DocumentsService(root=root)
        return _wiki_service_cache["svc"]

    def _wiki_read(rel: str) -> str | None:
        """One page's text, or None when the path does not resolve INSIDE the wiki root.

        EVERY disk read in these routes goes through here, because "the path came from a
        server-side walk" is NOT the same as "the path is inside the root". `rglob` yields
        symlinked FILES (it declines to recurse into symlinked *directories*, which is a
        different guarantee) and `iterdir` lists them, so a walk can hand you a path that
        resolves anywhere on the box. Reading it directly leaked an out-of-root heading into a
        listing title and an out-of-root body into a search snippet.

        The service resolves before it reads — the same audited guard /api/wiki/page uses — so
        an escape raises here and the caller skips the page instead of serving it.
        """
        from prometheus.documents import DocumentsError

        try:
            doc = _wiki_service().read(rel)
        except DocumentsError:
            return None
        except OSError:
            # An unreadable page (permissions, a dangling link) is skipped, not a 500 for the
            # whole listing. The service does not wrap this one — read() opens directly.
            return None
        # Content is capped by the service (256 KB); a page past that searches its head only.
        return None if doc.get("binary") else doc.get("content", "")

    def _wiki_title(text: str, stem: str) -> str:
        """First markdown heading, else the filename. Pages are agent-authored and normally lead
        with an H1, but a page that does not must still be nameable in a list."""
        for line in text.split("\n", 12)[:12]:
            if line.startswith("#"):
                return line.lstrip("#").strip() or stem
        return stem

    @app.get("/api/wiki/pages")
    async def list_wiki_pages(path: str = ""):
        """List a wiki directory. Empty path = the sections (topics/, projects/, …)."""
        from prometheus.documents import DocumentsError

        try:
            rel, entries = _wiki_service().list_dir(path)
        except DocumentsError as exc:
            return _documents_error(exc)
        out = []
        for e in entries:
            item = {"name": e.name, "type": e.type, "size": e.size, "mtime": e.mtime}
            if e.type == "file" and e.name.endswith(".md"):
                text = _wiki_read(f"{rel}/{e.name}" if rel else e.name)
                if text is None:
                    # Resolves outside the root (or is unreadable): /api/wiki/page would refuse
                    # it, so listing it would only offer a row that 403s on click.
                    continue
                item["title"] = _wiki_title(text, Path(e.name).stem)
            out.append(item)
        return {"path": rel, "entries": out}

    @app.get("/api/wiki/page")
    async def read_wiki_page(path: str):
        """One page's markdown. The path is client-supplied and therefore confined by the service."""
        from prometheus.documents import DocumentsError

        if not path.endswith(".md"):
            return JSONResponse(status_code=400, content={"error": "wiki pages are .md files"})
        try:
            doc = _wiki_service().read(path)
        except DocumentsError as exc:
            return _documents_error(exc)
        return doc

    @app.get("/api/wiki/search")
    async def search_wiki(q: str, limit: int = 20):
        """Substring search over page titles and bodies — "what does it know about X".

        DELIBERATELY not the FTS path /api/search uses: that indexes conversations, this walks a
        few hundred agent-authored markdown files. A grep is honest at this size and needs no
        index to fall out of date. No client string ever reaches the filesystem — but a
        server-generated path is not automatically an in-root path, so each page is still read
        through _wiki_read's guard.
        """
        needle = (q or "").strip().lower()
        if len(needle) < 2:
            return {"query": q, "returned": 0, "results": []}
        root = get_wiki_root()
        if not root.exists():
            return {"query": q, "returned": 0, "results": []}
        capped = max(1, min(int(limit), 100))
        results: list[dict] = []
        truncated = False
        for page in sorted(root.rglob("*.md")):
            rel = str(page.relative_to(root))
            body = _wiki_read(rel)
            if body is None:
                continue
            title = _wiki_title(body, page.stem)
            in_title = needle in title.lower()
            in_path = needle in rel.lower()
            idx = body.lower().find(needle)
            if not (in_title or in_path or idx >= 0):
                continue
            # Counted only once the page is known to MATCH, so `truncated` means "there were
            # more hits", not "the walk stopped somewhere".
            if len(results) >= capped:
                truncated = True
                break
            snippet = ""
            if idx >= 0:
                start = max(0, idx - 60)
                snippet = body[start : idx + 140].replace("\n", " ").strip()
            results.append({
                "path": rel,
                "section": rel.split("/")[0] if "/" in rel else "",
                "title": title,
                "snippet": snippet,
                # Where the match was: a title hit, a path hit and a body hit are different
                # answers to "does it know about X". These stay SEPARATE — folding the path into
                # in_title made topics/vault-runbook.md titled "Daily Notes" claim "runbook" was
                # in its title, which is what a client renders a name-match badge from.
                "in_title": in_title,
                "in_path": in_path,
                "mtime": page.stat().st_mtime,
            })
        # `returned` alone cannot distinguish "that is all of them" from "that is the first 20
        # in path order", and this walk is not relevance-ranked.
        return {"query": q, "returned": len(results), "truncated": truncated, "results": results}

    @app.get("/api/wiki/stats")
    async def get_wiki_stats():
        wiki_dir = get_wiki_root()
        if not wiki_dir.exists():
            return {"page_count": 0, "entity_counts": {}, "last_compiled": None}

        entity_counts: dict[str, int] = {}
        page_count = 0
        for subdir in wiki_dir.iterdir():
            if subdir.is_dir() and subdir.name not in {"queries", "__pycache__"}:
                count = len(list(subdir.glob("*.md")))
                entity_counts[subdir.name] = count
                page_count += count

        log = wiki_dir / "wiki_log.md"
        last_compiled = log.stat().st_mtime if log.exists() else None

        return {
            "page_count": page_count,
            "entity_counts": entity_counts,
            "last_compiled": last_compiled,
        }

    # ── LCM / Context ──────────────────────────────────────────────

    def _split_of(result: Any) -> tuple[int | None, int | None]:
        """The fresh/summary token split, or (None, None) when it is not sound.

        Read defensively and VALIDATED, for two reasons:

        * ``result`` is duck-typed at this boundary. Requiring the attributes
          outright means any object without them (an older assembler, a
          caller's own stand-in) raises into the except below and collapses the
          WHOLE response to the unmeasured shape — losing the total and the
          limit as well, over a missing optional field. Found the hard way: the
          first version of this did exactly that to eight existing tests.
        * ``AssemblyResult`` defaults the split to 0/0 so positional
          construction stays valid. A result built without it therefore reports
          0/0 against a non-zero total, which a client would draw as "all free
          space" — a confident picture of a context that is actually full.

        The identity ``fresh + summary == total`` is the thing that makes a
        segmented bar honest, so it is checked here rather than assumed. If it
        does not hold, there is no split to publish and the client draws one
        unsegmented fill.
        """
        fresh = getattr(result, "fresh_tokens", None)
        summary = getattr(result, "summary_tokens", None)
        if fresh is None or summary is None:
            return None, None
        if fresh + summary != getattr(result, "total_tokens", None):
            return None, None
        return fresh, summary

    @app.get("/api/lcm/{session_id}")
    async def get_lcm_state(session_id: str):
        """Context-window state for the Beacon panel.

        The budget is RESOLVED — same resolver the loop budgets with. It was
        four hardcoded 24000s, and the third of them was the damaging one: it
        was the ``token_budget=`` argument, so this endpoint did not merely
        mislabel the denominator, it ASSEMBLED a context against a window
        that does not exist. Every number it returned described a parallel
        session. On the live deploy, real utilisation of 9888/32768 (30%)
        rendered as 41%.

        ``limit: null`` with ``limit_source: "unknown"`` is a real answer, not
        a defect — the same convention the judge/cost surfaces already use
        (unrecorded is "unknown", never a confident fake). Assembly is then
        SKIPPED rather than run against a guess, and ``assembled: false``
        marks the zeros as "not measured" instead of "measured zero".
        """
        # The window of the model THIS session is on — a cloud or backend
        # override has its own — not the primary's. Falls back to the primary
        # when no router is wired (web-only boots).
        _router = getattr(app.state, "model_router", None)
        if _router is not None:
            _eff = _effective_model(_router, session_id)
            limit, limit_source = _resolved_context_limit(
                model=_eff.get("model"), backend=_eff.get("backend"),
            )
        else:
            limit, limit_source = _resolved_context_limit()

        def _unmeasured(reason: str) -> dict[str, Any]:
            # Zeros kept for shape compatibility with existing clients; the
            # `assembled` flag is what tells them the zeros aren't readings.
            return {
                "session_id": session_id,
                "total_tokens": 0,
                "limit": limit,
                "limit_source": limit_source,
                "compression_ratio": 0,
                "fresh_count": 0,
                "summary_count": 0,
                # null, not 0: nothing was assembled, so there is no split to
                # report. Zeros here would draw an empty two-segment bar, which
                # claims a measured breakdown of nothing.
                "fresh_tokens": None,
                "summary_tokens": None,
                "assembled": False,
                "reason": reason,
            }

        if not lcm_engine:
            return _unmeasured("lcm_engine_unwired")

        if limit is None:
            # Nothing detected and nothing configured. Inventing a plausible
            # window here is exactly the bug being removed — Beacon renders an
            # unknown denominator instead.
            return _unmeasured("context_limit_unknown")

        try:
            result = lcm_engine.assemble(session_id, token_budget=limit)
        except Exception:
            # Don't silently disguise a real failure as "no data" — that hid the
            # missing get_leaf_summaries for a long time. Log it; still return a
            # safe zeros shape so the panel degrades instead of 500-ing.
            import logging

            logging.getLogger(__name__).exception(
                "LCM assemble failed for session %s — returning empty context state", session_id
            )
            return _unmeasured("assemble_failed")

        _fresh_tokens, _summary_tokens = _split_of(result)
        body = {
            "session_id": session_id,
            "total_tokens": result.total_tokens,
            "limit": limit,
            "limit_source": limit_source,
            "compression_ratio": result.compression_ratio,
            "fresh_count": len(result.fresh_messages),
            "summary_count": len(result.summaries),
            # The two halves total_tokens is the sum of — the assembler's own
            # arithmetic, not a re-estimate. Published ONLY when they actually
            # reconstruct the total (see _split_of): a split that does not add
            # up cannot be drawn inside the bar honestly.
            "fresh_tokens": _fresh_tokens,
            "summary_tokens": _summary_tokens,
            "assembled": True,
            "basis": "lcm_assembly",
        }

        # WHAT THE METER SHOWS IS WHAT THE MODEL WAS SENT. The assembly above is the LCM store's
        # view of the conversation — its text only. The loop's request also carries the system
        # prompt, the tool schemas, and every tool call and result, so the assembly under-reports
        # an agent session by an order of magnitude: 4,018 here against 110k-243k sent per round
        # on a live session (2026-09-23), while the agent itself was reporting its context full.
        # When the provider has counted a request for this session, that count IS the answer.
        #
        # The split is dropped with it: fresh + summary sum to the ASSEMBLY's total, not to this
        # one, and a split that does not reconstruct the total cannot be drawn inside the bar
        # (clients already treat null as "no split"). The store's own counts and ratio stay — they
        # are true statements about the conversation store, and Status shows them as such.
        measured = _last_request(session_id)
        if measured is not None:
            body.update({
                "total_tokens": measured["input_tokens"],
                "fresh_tokens": None,
                "summary_tokens": None,
                "basis": "last_request",
                "measured_model": measured["model"],
                "measured_at": measured["timestamp"],
            })
        return body

    def _last_request(session_id: str) -> dict[str, Any] | None:
        """The loop's last measured prompt for *session_id*, or None. Never raises: a telemetry
        problem degrades the meter to the assembly figure (labelled as such by ``basis``) rather
        than failing the route."""
        try:
            from prometheus.telemetry.tracker import get_telemetry_handle

            tel = get_telemetry_handle()
            if tel is None or not hasattr(tel, "last_request_tokens"):
                return None
            return tel.last_request_tokens(session_id)
        except Exception:
            import logging

            logging.getLogger(__name__).warning(
                "last_request_tokens failed for %s — reporting the assembly figure", session_id,
                exc_info=True,
            )
            return None

    # ── Global conversation search (Beacon ⌘⇧F) ────────────────────
    # Spec: beacon-search-spec.md v2 (frozen; review delta: POST-only). Two
    # independent corpora — lcm_messages and lcm_summaries — are NEVER
    # cross-rank-merged: BM25 scores across the two FTS tables are not
    # comparable, so the response is grouped per scope and Beacon renders
    # two buckets.
    #
    # POST-only, deliberately: a GET querystring lands in access logs, and
    # search terms over private conversations are sensitive. An endpoint kept
    # "for curl convenience" that carries a known privacy leak into
    # production is the shape that gets forgotten — so there is no GET.
    # curl -X POST -d '{"q":"…"}' is the test path.

    _SEARCH_MIN_QUERY_LEN = 3
    _SEARCH_DEFAULT_LIMIT = 20
    _SEARCH_MAX_LIMIT = 50

    def _search_params(q: str, session_id: str | None, scope: str, limit: int):
        """Validate search inputs; raise (status, error) tuples on rejection."""
        q = (q or "").strip()
        if len(q) < _SEARCH_MIN_QUERY_LEN:
            raise ValueError(
                f"query must be at least {_SEARCH_MIN_QUERY_LEN} characters"
            )
        if scope not in ("messages", "summaries", "both"):
            raise ValueError("scope must be one of messages|summaries|both")
        try:
            limit = int(limit)
        except (TypeError, ValueError):
            raise ValueError("limit must be an integer")
        limit = max(1, min(limit, _SEARCH_MAX_LIMIT))
        return q, session_id or None, scope, limit

    async def _do_search(q, session_id, scope, limit, who: Scope):
        from datetime import datetime, timezone

        try:
            q, session_id, scope, limit = _search_params(q, session_id, scope, limit)
        except ValueError as e:
            return JSONResponse(status_code=400, content={"error": str(e)})
        # Device scoping. Naming a session you do not own is a 404; naming none
        # means "every session", which for a device means every session IT owns
        # (searched one at a time, then merged by score — the store takes a single
        # session id, and filtering after the fact would let other sessions' hits
        # use up the limit).
        _mine = _access.owned_ids(who)
        if _mine is not None and session_id is not None and session_id not in _mine:
            return _unknown_session()
        _targets: list[str | None] = (
            [session_id] if (session_id is not None or _mine is None) else sorted(_mine)
        )

        async def _hits(search_fn):
            found: list[dict] = []
            for _sid in _targets:
                found.extend(await asyncio.to_thread(search_fn, q, session_id=_sid, limit=limit))
            if len(_targets) > 1:  # merged across a device's own sessions: best (lowest) rank first
                found.sort(key=lambda h: h["score"])
                found = found[:limit]
            return found

        lcm = getattr(app.state, "lcm_engine", None)
        if lcm is None:
            return JSONResponse(
                status_code=503,
                content={"error": "search unavailable — lcm_engine not wired"},
            )

        messages_out: list[dict] = []
        summaries_out: list[dict] = []

        if scope in ("messages", "both"):
            hits = await _hits(lcm.conversation_store.search_snippets)
            messages_out = [
                {
                    "kind": "message",
                    "session_id": h["session_id"],
                    "message_id": str(h["row_id"]),  # rowid — the wire cursor contract
                    "uuid": h["uuid"],
                    "role": h["role"],
                    "snippet": h["snippet"],
                    "score": h["score"],
                    "ts": datetime.fromtimestamp(h["timestamp"], tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
                for h in hits
            ]

        if scope in ("summaries", "both"):
            hits = await _hits(lcm.summary_store.search_snippets)
            # One batched UUID→rowid lookup across every hit's anchors: the rowid is
            # the durable scroll cursor (same id space as ?since= / message_id above),
            # which is what lets a client jump to the exact anchored message.
            all_anchor_ids = [a for h in hits for a in h["anchor_message_ids"]]
            rowid_by_uuid = await asyncio.to_thread(
                lcm.conversation_store.rowids_for_message_ids, all_anchor_ids
            )
            summaries_out = [
                {
                    "kind": "summary",
                    "session_id": h["session_id"],
                    "summary_id": h["summary_id"],
                    "anchor_message_ids": h["anchor_message_ids"],
                    # Additive: anchor UUID → rowid, as a map so the correspondence is
                    # explicit rather than positional — an anchor whose message no
                    # longer exists is simply absent, with no index ambiguity. Rowids
                    # are serialized as strings, matching message_id above: one
                    # representation for the rowid space across the whole contract.
                    "anchor_row_ids": {
                        a: str(rowid_by_uuid[a])
                        for a in h["anchor_message_ids"]
                        if a in rowid_by_uuid
                    },
                    "depth": h["depth"],
                    "snippet": h["snippet"],
                    "summary_text": h["summary_text"],
                    "score": h["score"],
                    "ts": datetime.fromtimestamp(h["created_at"], tz=timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                }
                for h in hits
            ]

        return {
            "query": q,
            "returned": len(messages_out) + len(summaries_out),
            "messages": messages_out,
            "summaries": summaries_out,
        }

    @app.post("/api/search")
    async def search_post(request: Request):
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be valid JSON"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be a JSON object"})
        return await _do_search(
            body.get("q", ""),
            body.get("session_id"),
            body.get("scope", "both"),
            body.get("limit", _SEARCH_DEFAULT_LIMIT),
            _scope(request),
        )

    # ── SENTINEL ────────────────────────────────────────────────────

    @app.get("/api/sentinel")
    async def get_sentinel():
        if not signal_bus:
            return {
                "state": "idle",
                "last_dream": None,
                "dream_count": 0,
                "idle_since": None,
                "dream_log_tail": [],
            }

        recent = signal_bus.recent(limit=100)
        dream_signals = [s for s in recent if s.kind.startswith("dream_")]
        idle_signals = [s for s in recent if s.kind == "idle_start"]

        # Determine current state
        state = "active"
        if dream_signals and dream_signals[0].kind == "dream_start":
            state = "dreaming"
        elif idle_signals:
            state = "idle"

        # Build dream log from recent signals
        dream_count = len([s for s in recent if s.kind == "dream_complete"])
        last_dream = None
        if dream_signals:
            completes = [s for s in dream_signals if s.kind == "dream_complete"]
            if completes:
                last_dream = completes[0].timestamp

        return {
            "state": state,
            "last_dream": last_dream,
            "dream_count": dream_count,
            "idle_since": idle_signals[0].timestamp if idle_signals else None,
            "dream_log_tail": [],  # Populated from dream_log.md in production
        }

    # ── Events (SignalBus Persistence sprint) ──────────────────────

    def _feed_row_visible(who: Scope, row: dict[str, Any], *, loopback_only_origin: bool = False) -> bool:
        """May *who* read this stored signal row? The WebSocket's rule, applied to the stored feeds.

        A row that names a session goes to that session's owner. An approval row names none, yet it carries
        another session's pending call (tool, description, extents, redacted arguments), so it goes through
        ``SessionAccess.approval_visible`` exactly as the live frame does (GHSA-ff4g-4jxf-f2xr). Fails closed.
        Loopback-port browser origins are excluded from all approval surfaces, so approval rows are always
        withheld for them.
        """
        if loopback_only_origin and row.get("signal_type") in APPROVAL_SIGNAL_TYPES:
            return False
        event = {"payload": row.get("payload")}
        try:
            if not _access.frame_visible(who, event):
                return False
            if row.get("signal_type") in APPROVAL_SIGNAL_TYPES:
                return _access.approval_visible(who, event, getattr(app.state, "approval_queue", None))
            return True
        except Exception:
            logger.warning("device scoping could not decide a stored %s row: withheld",
                        row.get("signal_type"), exc_info=True)
            return False


    @app.get("/api/events/recent")
    async def get_events_recent(
        request: Request,
        limit: int = 50, type: str | None = None, types: str | None = None,
        since: str | None = None, session_id: str | None = None,
    ):
        """Hydrate Beacon's activity feed from the durable signal_events tail.

        Closes the "blank activity feed until something happens" UX gap:
        the UI calls this on mount, then subscribes to live events via the
        existing WebSocket bridge (which broadcasts emissions in real time).

        Query params:
          - limit (int, default 50, capped to 500): max rows.
          - type (str, optional): single signal_type filter
            (``skill_created``, ``memory_updated``, …).
          - types (str, optional): several, comma-separated; wins over type.
          - since (ISO8601, optional): only rows at or after it.
          - session_id (str, optional): only rows whose payload names that
            chat session — a reconnecting Beacon backfills one
            conversation's desktop action log with
            ``types=computer_step,computer_task_ended&session_id=…&since=…``.
        """
        from prometheus.telemetry.tracker import get_telemetry_handle

        # Device scoping: another session's events are conversation content (a
        # teacher escalation carries the user's request and the model's reply).
        who = _scope(request)
        if session_id and not _access.owns(who, session_id):
            return _unknown_session()
        tel = get_telemetry_handle()
        if tel is None:
            return []
        capped_limit = max(1, min(int(limit), 500))
        wanted = [t.strip() for t in (types or "").split(",") if t.strip()]
        rows = tel.signal_events_since(
            since,
            signal_type=type,
            signal_types=wanted or None,
            limit=capped_limit,
            session_id=session_id or None,
        )
        # Already shaped as the spec expects (dicts with id, timestamp,
        # signal_type, payload, source_subsystem). A device gets the rows that name
        # its sessions plus the daemon-level ones that name none, so it can come
        # back with fewer than `limit` rows. An approval row is never daemon-level.
        loopback_only = bool(getattr(request.state, "loopback_only_origin", False))
        return [r for r in rows if _feed_row_visible(who, r, loopback_only_origin=loopback_only)]

    # ── Activity feed (Polish sprint WS2) ──────────────────────────
    # Alias for /api/events/recent under the "activity" namespace. The
    # Beacon frontend calls this on mount to hydrate the live feed before
    # subscribing to the WebSocket.

    @app.get("/api/activity/recent")
    async def get_activity_recent(request: Request, limit: int = 100, type: str | None = None):
        """Recent durable signal-bus events, capped at *limit* (max 500)."""
        from prometheus.telemetry.tracker import get_telemetry_handle

        tel = get_telemetry_handle()
        if tel is None:
            return []
        capped = max(1, min(int(limit), 500))
        rows = tel.signal_events_since(signal_type=type, limit=capped)
        # Same rule as /api/events/recent: a device's feed holds only its own sessions' events
        # and the daemon-level ones.
        who = _scope(request)
        loopback_only = bool(getattr(request.state, "loopback_only_origin", False))
        return [r for r in rows if _feed_row_visible(who, r, loopback_only_origin=loopback_only)]

    # ── Persona ────────────────────────────────────────────────────

    @app.get("/api/soul")
    async def get_soul():
        """The persona (``<config dir>/SOUL.md``) the daemon puts into every prompt, for the owner to read.

        Operator only (route_access.OPERATOR_ONLY): a scoped device is refused by the middleware. The file is opened
        without following a link, so a SOUL.md pointed at a key or another floored file answers 409, never its
        contents; a file over ``SOUL_MAX_BYTES`` answers 413 unread.
        """
        import stat as _stat

        from prometheus.config.paths import config_dir_path

        path = config_dir_path() / "SOUL.md"
        try:
            fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
        except FileNotFoundError:
            return JSONResponse(status_code=404, content={"error": "not_found", "rev": ""})
        except OSError:
            if path.is_symlink():
                return JSONResponse(status_code=409, content={"error": "not_a_regular_file"})
            return JSONResponse(status_code=503, content={"error": "unreadable"})
        with os.fdopen(fd, "rb") as fh:
            st = os.fstat(fh.fileno())
            if not _stat.S_ISREG(st.st_mode):
                return JSONResponse(status_code=409, content={"error": "not_a_regular_file"})
            if st.st_size > SOUL_MAX_BYTES:
                return JSONResponse(status_code=413, content={"error": "too_large", "limit": SOUL_MAX_BYTES})
            raw = fh.read(SOUL_MAX_BYTES + 1)
        if len(raw) > SOUL_MAX_BYTES:
            return JSONResponse(status_code=413, content={"error": "too_large", "limit": SOUL_MAX_BYTES})
        from prometheus.web.soul_routes import soul_rev

        # rev: what PUT /api/soul takes back as base_rev, so a save never overwrites a change it did not see.
        return {"content": raw.decode("utf-8", errors="replace"), "bytes": len(raw), "modified_at": st.st_mtime,
                "rev": soul_rev(raw)}

    # ── Memory (Polish sprint WS2) ─────────────────────────────────

    @app.get("/api/memory/current")
    async def get_memory_current():
        """Return current MEMORY.md and USER.md content with usage stats."""
        try:
            from prometheus.memory.hermes_memory_tool import (
                _MEMORY_MAX_CHARS,
                _USER_MAX_CHARS,
                get_memory_store,
                get_user_store,
            )
        except Exception:
            return {"memory": None, "user": None, "error": "memory module unavailable"}

        def _snapshot(store, limit: int) -> dict[str, Any]:
            entries = store.list_entries()
            chars = sum(len(e) + 1 for e in entries)
            return {
                "entries": list(entries),
                "char_count": chars,
                "char_limit": limit,
                "entry_count": len(entries),
                "content": "\n".join(entries),
            }

        return {
            "memory": _snapshot(get_memory_store(), _MEMORY_MAX_CHARS),
            "user": _snapshot(get_user_store(), _USER_MAX_CHARS),
        }

    @app.put("/api/memory/current")
    async def put_memory_current(request: Request):
        """Replace MEMORY.md / USER.md content (Beacon's Memory editor).

        Body: {"memory": "<full text>" | null, "user": "<full text>" | null} — null/absent
        leaves that file untouched. Writes go through the SAME FileMemoryStore the agent's
        memory tool uses (per-entry sanitize + char budgets); the previous content is
        snapshotted to ~/.prometheus/memory-history/ first, so every edit is reversible.
        Rejects over-budget content with 400 BEFORE touching the file.
        """
        try:
            from prometheus.memory.hermes_memory_tool import (
                _MEMORY_MAX_CHARS,
                _USER_MAX_CHARS,
                get_memory_store,
                get_user_store,
            )
        except Exception:
            return JSONResponse(status_code=503, content={"error": "memory module unavailable"})

        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "body must be JSON"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={"error": "body must be an object"})

        from datetime import datetime, timezone

        def _snapshot_file(store) -> None:
            path = store._path
            if not path.exists():
                return
            history = path.parent / "memory-history"
            history.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            (history / f"{stamp}-{path.name}").write_bytes(path.read_bytes())

        def _apply(store, raw: str, limit: int, label: str):
            entries = [line.strip() for line in raw.splitlines() if line.strip()]
            total = sum(len(e) + 1 for e in entries)
            if total > limit:
                return f"{label}: {total} chars exceeds the {limit} budget"
            _snapshot_file(store)
            store.clear()
            for e in entries:
                store.add(e)
            return None

        results: dict[str, Any] = {}
        for key, store, limit, label in (
            ("memory", get_memory_store(), _MEMORY_MAX_CHARS, "MEMORY.md"),
            ("user", get_user_store(), _USER_MAX_CHARS, "USER.md"),
        ):
            raw = body.get(key)
            if raw is None:
                continue
            if not isinstance(raw, str):
                return JSONResponse(status_code=400, content={"error": f"{key} must be a string"})
            # Optimistic concurrency (Beacon editor): base_<key> = the content the client loaded.
            # If the file moved since (the agent's memory tool writes the same store), refuse with
            # 409 + the current truth — the editor keeps the draft and rebases. Absent base = no
            # check (older clients keep last-writer-wins).
            base = body.get(f"base_{key}")
            if isinstance(base, str):
                current = "\n".join(store.list_entries())
                if base != current:
                    return JSONResponse(
                        status_code=409,
                        content={"error": f"{label} changed since it was loaded", "current": current},
                    )
            err = _apply(store, raw, limit, label)
            if err:
                return JSONResponse(status_code=400, content={"error": err})
            results[key] = len(store.list_entries())

        return {"ok": True, "written": results}

    # ── Skills (richer list + content + pin/unpin) ─────────────────

    @app.get("/api/skills/list")
    async def get_skills_list():
        """Auto-skills with state, pinned flag, file mtime and recorded use.

        Mirrors the cmd_skills_auto_list shape so the Beacon panel and
        the Telegram /skills command can be reasoned about together.
        ``loads`` and ``last_loaded_at`` come from the skill-load counter
        (0 and null when no load is recorded, or no counter is wired);
        ``last_modified`` is the file's mtime, which is not a use.
        """
        try:
            from prometheus.config.paths import get_config_dir
            from prometheus.learning.skill_state import SkillStateStore
        except Exception:
            return []

        auto_dir = get_config_dir() / "skills" / "auto"
        if not auto_dir.is_dir():
            return []

        from prometheus.gateway.commands import skill_loads_for

        tel = getattr(app.state, "telemetry", None)
        try:
            stats = tel.skill_load_stats() if hasattr(tel, "skill_load_stats") else {}
        except Exception:  # a read failure must not break the list
            stats = {}

        store = SkillStateStore()
        rows: list[dict[str, Any]] = []
        for path in sorted(auto_dir.glob("*.md")):
            if path.name.startswith("_"):
                continue
            name = path.stem
            rec = store.get_skill(name)
            try:
                mtime = path.stat().st_mtime
            except OSError:
                mtime = 0.0
            loads = skill_loads_for(path, stats) or {}
            rows.append({
                "name": name,
                "pinned": rec.pinned,
                "state": rec.state,
                "first_seen_at": rec.first_seen_at,
                "last_modified": mtime,
                "loads": loads.get("loads", 0),
                "last_loaded_at": loads.get("last_loaded_at"),
                "size_bytes": path.stat().st_size if path.exists() else 0,
                "notes": rec.notes,
            })
        return rows

    @app.get("/api/skills/{name}")
    async def get_skill_content(name: str):
        """Return the SKILL.md content for *name* (auto/ first, then root)."""
        from prometheus.config.paths import get_config_dir

        if not name or "/" in name or ".." in name:
            return JSONResponse(status_code=400, content={"error": "invalid name"})

        skills_root = get_config_dir() / "skills"
        for candidate in (
            skills_root / "auto" / f"{name}.md",
            skills_root / f"{name}.md",
        ):
            if candidate.exists():
                try:
                    return {
                        "name": name,
                        "path": str(candidate),
                        "content": candidate.read_text(encoding="utf-8"),
                        "size_bytes": candidate.stat().st_size,
                        "last_modified": candidate.stat().st_mtime,
                    }
                except OSError as exc:
                    return JSONResponse(status_code=500, content={"error": str(exc)})
        return JSONResponse(status_code=404, content={"error": "skill not found"})

    @app.post("/api/skills/{name}/pin")
    async def pin_skill(name: str):
        try:
            from prometheus.learning.skill_state import SkillStateStore
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        if not name or "/" in name or ".." in name:
            return JSONResponse(status_code=400, content={"error": "invalid name"})
        rec = SkillStateStore().set_pinned(name, True)
        return {"name": name, "pinned": rec.pinned, "state": rec.state}

    @app.delete("/api/skills/{name}/pin")
    async def unpin_skill(name: str):
        try:
            from prometheus.learning.skill_state import SkillStateStore
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        if not name or "/" in name or ".." in name:
            return JSONResponse(status_code=400, content={"error": "invalid name"})
        rec = SkillStateStore().set_pinned(name, False)
        return {"name": name, "pinned": rec.pinned, "state": rec.state}

    # ── Tools: deferred loading (feat/deferred-tools-tier-aware) ────

    def _deferred_cfg() -> dict:
        """The live tools.deferred_loading dict (created if absent) — the SAME
        nested object the DynamicToolLoader holds, so a mutation here is what
        the next run's resolve_deferred() reads."""
        return config.setdefault("tools", {}).setdefault("deferred_loading", {})

    def _tool_loader():
        bridge = getattr(app.state, "ws_bridge", None)
        lc = getattr(bridge, "loop_context", None)
        # The router's: the context keeps the adapter of the boot, and a server's answer about tool calls can replace it.
        current = getattr(getattr(lc, "model_router", None), "primary_adapter", None)
        return getattr(lc, "tool_loader", None), current or getattr(lc, "adapter", None)

    def _deferred_status() -> dict:
        from prometheus.context.dynamic_tools import _normalize_enabled

        cfg = _deferred_cfg()
        configured = _normalize_enabled(cfg.get("enabled", "auto"))
        loader, adapter = _tool_loader()
        full = stubs = None
        catalog_mode = getattr(loader, "catalog_mode", None)
        if loader is not None and hasattr(loader, "resolve_deferred"):
            effective, source = loader.resolve_deferred(adapter)
            if hasattr(loader, "offered_for_run"):
                full, stubs = (len(x) for x in loader.offered_for_run(effective))
                advertised = full + stubs
            else:
                advertised = len(loader.schemas_for_run(effective))
            total = len(loader.schemas_for_run(False))
        else:
            # Web-only mode (no agent loop wired): report config, not effect.
            effective, source = None, "daemon loop not wired — cannot resolve"
            advertised = total = None
        return {
            "configured": configured,
            "effective": effective,
            "source": source,
            # Tools the next run offers: every one under local_catalog
            # "stubs" (full schema + stubs), the always_loaded set under "names".
            "advertised_count": advertised,
            "full_schema_count": full,
            "stub_count": stubs,
            "local_catalog": catalog_mode,
            "total_tools": total,
            "always_loaded": list(cfg.get("always_loaded", [])),
            "always_loaded_applies": catalog_mode == "names" if catalog_mode else None,
            # The UI must repeat this verbatim: nothing here is live-applied.
            "applies": "next run start",
        }

    @app.get("/api/tools/deferred")
    async def get_deferred_tools():
        """Deferred-loading state: configured tri-state, EFFECTIVE resolution
        and its source ("auto → enabled (local provider)" vs "explicitly
        disabled"), and the advertised/total schema counts."""
        return _deferred_status()

    @app.put("/api/tools/deferred")
    async def put_deferred_tools(body: dict):
        """Set the tri-state override. Body: {"enabled": true|false|"auto"}.

        "auto" IS the cleared state (there is no separate delete — auto means
        "no explicit override"). Applies at the NEXT run start: the loader
        re-reads the value when a run begins and freezes the advertised set
        for that run — a run already in flight is never touched.

        Persists to the live YAML the same way the boot-time config drift
        guard does (yaml.dump of the shared dict), so the choice survives a
        daemon restart. Best-effort on the file write: the in-memory update
        alone already changes the next run, and a read-only config volume
        shouldn't 500 the toggle — the response says which happened.
        """
        if not isinstance(body, dict) or "enabled" not in body:
            return JSONResponse(
                status_code=400,
                content={"error": 'body must be {"enabled": true|false|"auto"}'},
            )
        value = body["enabled"]
        if not (isinstance(value, bool) or (isinstance(value, str) and value.strip().lower() == "auto")):
            return JSONResponse(
                status_code=400,
                content={"error": f"enabled must be true, false, or \"auto\" — got {value!r}"},
            )
        normalized = value if isinstance(value, bool) else "auto"

        # 1. In-memory: the shared config dict + the live loader (if wired).
        _deferred_cfg()["enabled"] = normalized
        loader, _ = _tool_loader()
        if loader is not None and hasattr(loader, "set_configured"):
            loader.set_configured(normalized)

        # 2. Durable: surgical write to the on-disk YAML. Deliberately NOT
        # yaml.dump(config): the runtime dict has env-var secrets merged into
        # it (env_override.py maps ANTHROPIC_API_KEY, the Telegram token, etc.
        # into config["providers"]/["gateway"]) — dumping it would copy live
        # credentials out of the 0600 env file into the repo-dir YAML. Instead:
        # fresh-load the file (which contains only what the user put there),
        # set the ONE key, write that back. Best-effort: the in-memory update
        # above already governs the next run; a read-only volume must not 500
        # the toggle — the response reports which layers took.
        persisted = False
        try:
            import yaml as _yaml

            cfg_path = Path("config/prometheus.yaml")
            if not cfg_path.exists():
                from prometheus.config.paths import get_config_dir

                cfg_path = get_config_dir() / "prometheus.yaml"
            if cfg_path.exists():
                original = cfg_path.read_text(encoding="utf-8")
                literal = "true" if normalized is True else (
                    "false" if normalized is False else '"auto"'
                )
                updated = _set_yaml_scalar_preserving_comments(
                    original, ["tools", "deferred_loading", "enabled"], literal
                )

                # VERIFY BEFORE WRITING. A text edit can be wrong in ways a
                # dict assignment cannot, so the result must re-parse to the
                # value we asked for, and must not have lost a comment line. If
                # either check fails the file is left exactly as it was and the
                # response reports persisted=False — the in-memory update above
                # already governs the next run, so a refused write costs the
                # durability of the choice and nothing else.
                reparsed = _yaml.safe_load(updated) or {}
                got = (
                    reparsed.get("tools", {})
                    .get("deferred_loading", {})
                    .get("enabled", "<<missing>>")
                )
                comments_before = sum(
                    1 for ln in original.splitlines() if ln.lstrip().startswith("#")
                )
                comments_after = sum(
                    1 for ln in updated.splitlines() if ln.lstrip().startswith("#")
                )
                if got == normalized and comments_after == comments_before:
                    cfg_path.write_text(updated, encoding="utf-8")
                    persisted = True
                else:
                    logger.warning(
                        "Refusing to persist tools.deferred_loading.enabled to "
                        "%s: surgical edit did not verify (value=%r expected %r, "
                        "comments %d -> %d). File left unchanged.",
                        cfg_path, got, normalized, comments_before, comments_after,
                    )
        except Exception:
            logger.warning("deferred-loading toggle: config persist failed", exc_info=True)

        return {**_deferred_status(), "persisted": persisted}

    # ── Cron ────────────────────────────────────────────────────────

    @app.get("/api/cron")
    async def get_cron_jobs():
        try:
            from prometheus.gateway.cron_service import load_cron_jobs
            return load_cron_jobs()
        except Exception:
            return []

    @app.post("/api/cron")
    async def create_cron_job(body: dict):
        """Create a cron job. Body: {name, schedule, command, cwd?, enabled?}.

        `schedule` must be a valid 5-field cron expression (the REST surface is
        strict — natural-language parsing stays in the cron_create tool). Names
        are unique: a duplicate is 409, not a silent overwrite (use PUT to edit).
        """
        from prometheus.gateway.cron_service import (
            get_cron_job,
            upsert_cron_job,
            validate_cron_expression,
        )

        name = str(body.get("name", "")).strip()
        schedule = str(body.get("schedule", "")).strip()
        command = str(body.get("command", "")).strip()
        if not name or not schedule or not command:
            return JSONResponse(
                status_code=400,
                content={"error": "name, schedule and command are required"},
            )
        if not validate_cron_expression(schedule):
            return JSONResponse(
                status_code=400,
                content={"error": f"invalid cron expression: {schedule!r}"},
            )
        if get_cron_job(name) is not None:
            return JSONResponse(
                status_code=409,
                content={"error": f"cron job {name!r} already exists"},
            )
        # SECURITY: refuse to even store a job whose command would be blocked at
        # system trust (the execute path enforces this too — this is fail-fast).
        # THE CHOKE POINT, shared with the cron_create tool and the update
        # route: one resolution of the cwd, one gate decision. A tool-only fix
        # would leave this route — and it is the one a remote client uses.
        from prometheus.gateway.cron_scheduler import normalize_and_vet_cron_job

        allowed, resolved_cwd, reason = normalize_and_vet_cron_job(
            command, body.get("cwd"),
        )
        if not allowed:
            return JSONResponse(
                status_code=400,
                content={"error": f"rejected by SecurityGate: {reason}"},
            )
        job: dict[str, Any] = {
            "name": name,
            "schedule": schedule,
            "command": command,
            # Always persisted, always absolute. Previously the key was only
            # written when the caller supplied one, so "absent" meant "resolve
            # against whatever process runs it later".
            "cwd": resolved_cwd,
            "enabled": bool(body.get("enabled", True)),
        }
        upsert_cron_job(job)
        return JSONResponse(status_code=201, content={"ok": True, "job": get_cron_job(name)})

    @app.put("/api/cron/{name}")
    async def update_cron_job(name: str, body: dict):
        """Edit an existing cron job in place (merge of any of schedule/command/
        cwd/enabled). 404 if the name is unknown; 400 on an invalid schedule."""
        from prometheus.gateway.cron_service import (
            get_cron_job,
            upsert_cron_job,
            validate_cron_expression,
        )

        existing = get_cron_job(name)
        if existing is None:
            return JSONResponse(status_code=404, content={"error": "cron job not found"})
        if "schedule" in body:
            schedule = str(body.get("schedule", "")).strip()
            if not validate_cron_expression(schedule):
                return JSONResponse(
                    status_code=400,
                    content={"error": f"invalid cron expression: {schedule!r}"},
                )
            existing["schedule"] = schedule
        if "command" in body:
            command = str(body.get("command", "")).strip()
            if not command:
                return JSONResponse(status_code=400, content={"error": "command cannot be empty"})
            existing["command"] = command
        if "cwd" in body:
            existing["cwd"] = str(body["cwd"]) if body["cwd"] else None
        if "enabled" in body:
            existing["enabled"] = bool(body["enabled"])

        # Vet the RESULTING job, not the delta. Vetting per-field left a hole
        # this closes: a PUT changing ONLY the cwd touched no `command` branch,
        # so it was never vetted at all — the edit route could relocate an
        # already-approved command to ~/.ssh without any check running.
        # THE CHOKE POINT, same call as the tool and POST.
        from prometheus.gateway.cron_scheduler import normalize_and_vet_cron_job

        allowed, resolved_cwd, reason = normalize_and_vet_cron_job(
            str(existing.get("command", "")), existing.get("cwd"),
        )
        if not allowed:
            return JSONResponse(
                status_code=400,
                content={"error": f"rejected by SecurityGate: {reason}"},
            )
        existing["cwd"] = resolved_cwd
        upsert_cron_job(existing)  # replaces by name + recomputes next_run
        return {"ok": True, "job": get_cron_job(name)}

    @app.delete("/api/cron/{name}")
    async def remove_cron_job(name: str):
        from prometheus.gateway.cron_service import delete_cron_job

        if not delete_cron_job(name):
            return JSONResponse(status_code=404, content={"error": "cron job not found"})
        return {"ok": True, "name": name}

    @app.post("/api/cron/{name}/run")
    async def run_cron_job_now(name: str, request: Request):
        """Trigger a job immediately. Fire-and-forget: a job may run up to 300s, so
        the executor is dispatched as a background task and the call returns at once;
        the outcome surfaces via the job's last_run/last_status (re-GET /api/cron)."""
        # Paused (engine/pause.py): nothing new runs. Said here, not as a 'skipped' run after a 200.
        if (refusal := paused_response(request)) is not None:
            return refusal
        import asyncio

        from prometheus.gateway.cron_scheduler import execute_job
        from prometheus.gateway.cron_service import get_cron_job

        job = get_cron_job(name)
        if job is None:
            return JSONResponse(status_code=404, content={"error": "cron job not found"})

        async def _run() -> None:
            try:
                await execute_job(job)
            except Exception:  # never leave a fire-and-forget task's exception unretrieved
                pass

        asyncio.create_task(_run())
        return {"ok": True, "name": name, "started": True}

    # ── Files (Beacon file browser) ─────────────────────────────────
    #
    # Sandboxed read-only browse of the agent WORKSPACE (get_workspace_dir() —
    # ~/.prometheus/workspace, or $PROMETHEUS_WORKSPACE_DIR). Beacon Desktop runs
    # REMOTE from this host, so it can't read the workspace via local fs — this is
    # its only file access. Every path is resolved and confined to the root:
    # .. / absolute / symlink escapes are rejected (resolve() follows symlinks).

    _FILES_READ_CAP = 256 * 1024  # 256 KB text-preview cap

    def _files_root() -> Path:
        # PROMETHEUS_FILES_ROOT widens/repoints the BROWSE root only (read-only,
        # token-gated). One definition, shared with @-references (item 6) so the
        # composer's fallback scope IS the browse root — see references.py.
        from prometheus.web.references import default_files_root

        return default_files_root()

    def _safe_file_path(rel: str) -> Path | None:
        """Resolve `rel` under the workspace root; None if it escapes the root."""
        root = _files_root()
        candidate = (root / rel.lstrip("/")).resolve()
        if candidate == root or root in candidate.parents:
            return candidate
        return None

    @app.get("/api/files")
    async def list_files(path: str = ""):
        root = _files_root()
        target = _safe_file_path(path)
        if target is None:
            return JSONResponse(status_code=403, content={"error": "path escapes workspace"})
        if not target.exists() or not target.is_dir():
            return JSONResponse(status_code=404, content={"error": "directory not found"})
        try:
            children = sorted(target.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except OSError as exc:
            return JSONResponse(status_code=500, content={"error": f"listdir failed: {exc}"})
        entries = []
        for child in children:
            try:
                st = child.stat()
                is_dir = child.is_dir()
            except OSError:
                continue  # skip dangling symlinks / unreadable entries
            entries.append({
                "name": child.name,
                "type": "dir" if is_dir else "file",
                "size": 0 if is_dir else st.st_size,
                "mtime": st.st_mtime,
            })
        return {"path": "" if target == root else str(target.relative_to(root)), "entries": entries}

    @app.get("/api/files/read")
    async def read_file(path: str = ""):
        root = _files_root()
        target = _safe_file_path(path)
        if target is None:
            return JSONResponse(status_code=403, content={"error": "path escapes workspace"})
        if not target.exists() or not target.is_file():
            return JSONResponse(status_code=404, content={"error": "file not found"})
        size = target.stat().st_size
        with target.open("rb") as fh:
            raw = fh.read(_FILES_READ_CAP)
        binary = b"\x00" in raw
        content = ""
        if not binary:
            try:
                content = raw.decode("utf-8")
            except UnicodeDecodeError:
                binary = True
        return {
            "path": str(target.relative_to(root)),
            "size": size,
            "truncated": size > _FILES_READ_CAP,
            "binary": binary,
            "content": content,
        }

    # ── Artifacts (feat/artifacts-api) — the agent's OUTBOX, served by content id ──
    #
    # /api/files browses + text-previews the workspace; this pair DELIVERS files.
    # The agent publishes by saving into ~/.prometheus/files (get_artifacts_dir());
    # clients list the manifest and download by sha-derived id. No client-supplied
    # paths on the wire — the traversal class /api/files must defend against
    # simply doesn't exist here — ids survive renames, identical bytes dedup.
    # Scan-on-read + an mtime/size hash cache; no database, no watcher.
    # (Beacon: chat download chips; Beacon Desktop artifacts drawer later.)

    @app.get("/api/artifacts")
    async def list_artifacts():
        from prometheus.config.paths import get_artifacts_dir
        from prometheus.web.artifacts import scan_artifacts

        # scan_artifacts stats and HASHES every artifact. On a directory
        # holding gigabyte files that is minutes of CPU, and it ran on the
        # event loop — so listing artifacts stalled chat, the WebSocket and
        # the heartbeat together.
        return {
            "artifacts": await asyncio.to_thread(
                scan_artifacts, get_artifacts_dir()
            )
        }

    @app.get("/api/artifacts/{artifact_id}")
    async def download_artifact(artifact_id: str):
        from prometheus.config.paths import get_artifacts_dir
        from prometheus.web.artifacts import resolve_artifact

        target = resolve_artifact(get_artifacts_dir(), artifact_id)
        if target is None:
            return JSONResponse(status_code=404, content={"error": "unknown artifact id"})
        from fastapi.responses import FileResponse

        return FileResponse(
            target,
            filename=target.name,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    def _artifact_state_store():
        from prometheus.config.paths import get_data_dir
        from prometheus.web.artifact_state import ArtifactStateStore

        return ArtifactStateStore(get_data_dir())

    def _resolve_artifact_or_404(artifact_id: str):
        from prometheus.config.paths import get_artifacts_dir
        from prometheus.web.artifacts import resolve_artifact_entry

        resolved = resolve_artifact_entry(get_artifacts_dir(), artifact_id)
        if resolved is None:
            return None, None, JSONResponse(status_code=404, content={"error": "unknown artifact id"})
        return resolved[0], resolved[1], None

    @app.get("/api/artifacts/{artifact_id}/state")
    async def get_artifact_state(artifact_id: str):
        from prometheus.web.artifact_state import ArtifactStateError

        entry, _target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            return await asyncio.to_thread(
                _artifact_state_store().get_state, str(entry["state_key"]),
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.put("/api/artifacts/{artifact_id}/state/{key}")
    async def put_artifact_state_key(artifact_id: str, key: str, request: Request):
        import json as _json
        from prometheus.web.artifact_state import MAX_STATE_BYTES, ArtifactStateError

        entry, _target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        max_body = MAX_STATE_BYTES + 4096
        chunks: list[bytes] = []
        total = 0
        async for chunk in request.stream():
            total += len(chunk)
            if total > max_body:
                return JSONResponse(status_code=413, content={"error": "request body too large"})
            chunks.append(chunk)
        try:
            body = _json.loads(b"".join(chunks).decode("utf-8"))
        except Exception:
            return JSONResponse(status_code=400, content={"error": "JSON body required"})
        if not isinstance(body, dict) or "value" not in body:
            return JSONResponse(status_code=400, content={"error": "body must be an object with a 'value' field"})
        try:
            return await asyncio.to_thread(
                _artifact_state_store().set_key,
                str(entry["state_key"]),
                key,
                body["value"],
                artifact_name=str(entry["name"]),
                artifact_path=str(entry["path"]),
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.delete("/api/artifacts/{artifact_id}/state/{key}")
    async def delete_artifact_state_key(artifact_id: str, key: str):
        from prometheus.web.artifact_state import ArtifactStateError

        entry, _target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            return await asyncio.to_thread(
                _artifact_state_store().delete_key,
                str(entry["state_key"]),
                key,
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.delete("/api/artifacts/{artifact_id}/state")
    async def clear_artifact_state(artifact_id: str):
        from prometheus.web.artifact_state import ArtifactStateError

        entry, _target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            return await asyncio.to_thread(
                _artifact_state_store().clear_state,
                str(entry["state_key"]),
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.get("/api/artifacts/{artifact_id}/versions")
    async def list_artifact_versions(artifact_id: str):
        from prometheus.web.artifact_state import ArtifactStateError

        entry, target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            versions = await asyncio.to_thread(
                _artifact_state_store().list_versions,
                str(entry["state_key"]),
                str(entry["id"]),
                target,
            )
            return {
                "state_key": str(entry["state_key"]),
                "current_id": str(entry["id"]),
                "name": str(entry["name"]),
                "versions": versions,
            }
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.get("/api/artifacts/{artifact_id}/versions/{version_id}")
    async def get_artifact_version_bytes(artifact_id: str, version_id: str):
        from starlette.responses import Response as RawResponse
        from prometheus.web.artifact_state import ArtifactStateError

        entry, _target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            raw = await asyncio.to_thread(
                _artifact_state_store().read_version,
                str(entry["state_key"]),
                version_id,
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})
        return RawResponse(
            content=raw,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
        )

    @app.post("/api/artifacts/{artifact_id}/versions/{version_id}/restore")
    async def restore_artifact_version(artifact_id: str, version_id: str):
        from prometheus.config.paths import get_artifacts_dir
        from prometheus.web.artifact_state import ArtifactStateError

        entry, target, err = await asyncio.to_thread(_resolve_artifact_or_404, artifact_id)
        if err is not None:
            return err
        try:
            return await asyncio.to_thread(
                _artifact_state_store().restore_version,
                str(entry["state_key"]),
                version_id,
                target,
                outbox_root=get_artifacts_dir(),
            )
        except ArtifactStateError as exc:
            return JSONResponse(status_code=exc.status, content={"error": exc.message})

    # ── Documents Editor (SPRINT Documents Editor, Phase A) ─────────
    #
    # A confined, disk-backed writing surface under a GENERAL documents root
    # (config documents.root, default ~/.prometheus/documents) — distinct from
    # coding mode's per-run clone jail. Reuses the coding sandbox's path
    # confinement (resolve: traversal / absolute-outside / symlink-escape all
    # rejected) and the code_str_replace edit primitive; composes SecurityGate
    # denied-paths on top. read/save/edit are model-free; suggest is one-shot.

    def _documents_service():
        from prometheus.config.paths import get_documents_dir
        from prometheus.documents import DocumentsService
        from prometheus.permissions.checker import SecurityGate

        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        sec = cfg.get("security", {}) or {}
        docs_cfg = cfg.get("documents", {}) or {}
        root = (
            Path(docs_cfg["root"]).expanduser()
            if docs_cfg.get("root")
            else get_documents_dir()
        )
        from prometheus.config.shipped_defaults import resolve_denied_paths

        # Resolver, not the raw key: `or []` here meant a config omitting
        # denied_paths gave the documents sandbox NO boundary at all.
        denied = resolve_denied_paths(sec)
        # Defense in depth: denied paths feed BOTH the sandbox confinement and
        # the SecurityGate composed over it.
        #
        # DELIBERATELY NOT resolve_workspace_root(): this is the ONE reader
        # that must keep `.get()`'s bare None. Documents carry their OWN root
        # (above), and the template says so in as many words — "Coding runs,
        # documents, and the artifact outbox have their own confinement and
        # are not limited by this." Substituting the shipped default here
        # confines the editor to ~/.prometheus/workspace, which its root is
        # not under, and every write 403s. Found by the ADMISSION direction
        # (§2c): five test_api_documents cases went red while every breach
        # test stayed green — an over-correction is indistinguishable from a
        # working control unless something asserts the door still opens.
        # An operator who SET the key still gets the extra confinement, as
        # before; only the degenerate-default substitution is skipped.
        gate = SecurityGate(
            denied_paths=denied, workspace_root=sec.get("workspace_root"),
        )
        return DocumentsService(root, denied_paths=denied, gate=gate)

    def _documents_error(exc) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content={"error": exc.message})

    @app.get("/api/documents")
    async def list_documents(path: str = ""):
        from prometheus.documents import DocumentsError

        try:
            rel, entries = _documents_service().list_dir(path)
        except DocumentsError as exc:
            return _documents_error(exc)
        return {
            "path": rel,
            "entries": [
                {"name": e.name, "type": e.type, "size": e.size, "mtime": e.mtime}
                for e in entries
            ],
        }

    @app.get("/api/documents/content")
    async def read_document(path: str = ""):
        from prometheus.documents import DocumentsError

        if not path:
            return JSONResponse(status_code=400, content={"error": "path is required"})
        try:
            return _documents_service().read(path)
        except DocumentsError as exc:
            return _documents_error(exc)

    @app.put("/api/documents/content")
    async def save_document(body: dict):
        from prometheus.documents import DocumentsError

        path = str(body.get("path", "")).strip()
        if not path:
            return JSONResponse(status_code=400, content={"error": "path is required"})
        content = body.get("content", "")
        if not isinstance(content, str):
            return JSONResponse(status_code=400, content={"error": "content must be a string"})
        try:
            return _documents_service().save(path, content)
        except DocumentsError as exc:
            return _documents_error(exc)

    @app.post("/api/documents/edit")
    async def edit_document(body: dict):
        from prometheus.documents import DocumentsError

        path = str(body.get("path", "")).strip()
        # Accept the str_replace primitive's names, or the suggest mode's
        # {find, replace} aliases (so an approved redline applies unchanged).
        old_str = body.get("old_str", body.get("find", ""))
        new_str = body.get("new_str", body.get("replace", ""))
        if not path:
            return JSONResponse(status_code=400, content={"error": "path is required"})
        if not isinstance(old_str, str) or not isinstance(new_str, str):
            return JSONResponse(status_code=400, content={"error": "old_str/new_str must be strings"})
        try:
            result = await _documents_service().apply_edit(path, old_str, new_str)
        except DocumentsError as exc:
            return _documents_error(exc)
        if not result.ok:
            # The primitive's loud no-match / multi-match error — 422, file untouched.
            return JSONResponse(status_code=422, content={"ok": False, "error": result.error})
        return {"ok": True, "diff": result.diff}

    @app.post("/api/documents/suggest")
    async def suggest_document_edits(body: dict):
        from prometheus.documents import DocumentsError
        from prometheus.documents.ai import generate_suggestions

        path = str(body.get("path", "")).strip()
        instruction = str(body.get("instruction", "")).strip()
        if not path or not instruction:
            return JSONResponse(
                status_code=400, content={"error": "path and instruction are required"}
            )

        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        model_cfg = cfg.get("model", {}) or {}
        model_name = model_cfg.get("model") or app.state.current_model
        try:
            from prometheus.providers.registry import ProviderRegistry

            provider = ProviderRegistry.create(model_cfg)
        except Exception as exc:  # noqa: BLE001 — surface, never 500-with-traceback
            return JSONResponse(
                status_code=503, content={"error": f"model provider unavailable: {exc}"}
            )

        async def _gen(content: str, instr: str) -> list[dict]:
            return await generate_suggestions(provider, model_name, content, instr)

        try:
            edits = await _documents_service().suggest(path, instruction, _gen)
        except DocumentsError as exc:
            return _documents_error(exc)
        except Exception as exc:  # noqa: BLE001
            return JSONResponse(status_code=502, content={"error": f"suggest failed: {exc}"})
        return {
            "edits": [
                {
                    "find": e.find,
                    "replace": e.replace,
                    "reason": e.reason,
                    "applicable": e.applicable,
                    "note": e.note,
                }
                for e in edits
            ]
        }

    # ── Live recorder (record-a-skill: extension trace upload) ──────
    # Multipart upload from the browser extension: `events` + `metadata`
    # JSON strings plus `screenshot_N` JPEG parts (same field shape as the
    # old skillforge-web /api/live-upload). The deterministic DOM pipeline
    # turns the trace into a SKILL.md that is STAGED as a draft: the text of
    # the recorded pages ends up in it, so only the owner's Accept (the
    # skill-drafts routes below) writes skills/auto/ and serves it.

    import json as _lr_json
    import logging as _lr_logging

    _lr_log = _lr_logging.getLogger(__name__)
    _MAX_EVENTS_JSON_BYTES = 5 * 1024 * 1024
    _MAX_SCREENSHOT_BYTES = 2 * 1024 * 1024
    _MAX_SCREENSHOTS = 100
    _live_recorder_cache: dict[str, Any] = {}
    _uploads_in_flight = [0]   # recordings being processed now: they count against max_pending_drafts

    def _live_recorder_service():
        """Build (once) the LiveRecorderService from daemon state + config."""
        if "service" in _live_recorder_cache:
            return _live_recorder_cache["service"]

        from prometheus.learning.live_recorder.service import LiveRecorderService
        from prometheus.learning.live_recorder.step_verifier import StepVerifier

        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        model_cfg = cfg.get("model", {}) or {}
        lr_cfg = (cfg.get("learning", {}) or {}).get("live_recorder", {}) or {}

        creator = getattr(app.state, "skill_creator", None)
        provider = None
        if creator is None or lr_cfg.get("verify_steps", True):
            try:
                from prometheus.providers.registry import ProviderRegistry
                provider = ProviderRegistry.create(model_cfg)
            except Exception:
                _lr_log.warning("live recorder: model provider unavailable — "
                                "step verification disabled", exc_info=True)

        if creator is None:
            # Daemon didn't thread its SkillCreator (e.g. standalone web
            # launch). Build one — persist_skill_content makes no model
            # call, so a missing provider only disables verification.
            from prometheus.learning.skill_creator import SkillCreator
            from prometheus.skills.similarity import resolve_dedupe_threshold
            creator = SkillCreator(
                provider,
                model=model_cfg.get("model", "default"),
                telemetry=getattr(app.state, "telemetry", None),
                dedupe_threshold=resolve_dedupe_threshold(cfg.get("learning")),
            )
            bus = getattr(app.state, "signal_bus", None)
            if bus is not None:
                creator.signal_bus = bus

        verifier = None
        if provider is not None and lr_cfg.get("verify_steps", True):
            verifier = StepVerifier(
                provider,
                model=model_cfg.get("model", "default"),
                telemetry=getattr(app.state, "telemetry", None),
            )

        from prometheus.learning.cua_trace import CuaTraceConfig

        service = LiveRecorderService(
            creator,
            step_verifier=verifier,
            skill_registry=getattr(app.state, "skill_registry", None),
            cua_trace_config=CuaTraceConfig.from_config(cfg),
            draft_store=_skill_draft_store(),
        )
        _live_recorder_cache["service"] = service
        return service

    @app.post("/api/learning/live-upload")
    async def live_upload(request: Request):
        # A web page may not upload (a multipart POST is a "simple" request: no preflight, so the CORS layer
        # never gets a say). The one browser origin that may is a registered extension.
        origin = request.headers.get("origin")
        if origin is not None and not (origin.startswith("chrome-extension://")
                                       and _cors_policy.allows(origin, _RECORDING_UPLOAD_PATH)):
            return JSONResponse(status_code=400, content={
                "error": "browser_not_allowed",
                "detail": "a recording is uploaded by the recorder extension, not by a web page"})
        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        lr_cfg = (cfg.get("learning", {}) or {}).get("live_recorder", {}) or {}
        if not lr_cfg.get("enabled", True):
            return JSONResponse(
                status_code=503,
                content={"error": "live recorder disabled (learning.live_recorder.enabled: false)"},
            )
        # Drafts wait for the owner; a leaked upload credential must not be able to fill the disk with them. The
        # slot is reserved here, before any await, so simultaneous uploads count each other: waiting drafts plus
        # uploads still being processed may not pass the cap.
        # Always capped: a value that is not a positive whole number falls back to 25 (said in the log), so a typo
        # never turns the cap off.
        max_pending = lr_cfg.get("max_pending_drafts", 25)
        if not (isinstance(max_pending, int) and not isinstance(max_pending, bool) and max_pending > 0):
            logger.warning("learning.live_recorder.max_pending_drafts=%r is not a positive whole number; using 25",
                           max_pending)
            max_pending = 25
        waiting = [d for d in _skill_draft_store().list() if d.get("source") == "record_a_skill"]
        if len(waiting) + _uploads_in_flight[0] >= max_pending:
            return JSONResponse(status_code=429, content={
                "error": "too_many_drafts",
                "detail": f"{len(waiting)} recordings are waiting for the owner "
                          f"({_uploads_in_flight[0]} more arriving); accept or reject some before uploading "
                          f"more (learning.live_recorder.max_pending_drafts: {max_pending})"})
        _uploads_in_flight[0] += 1
        try:
            return await _live_upload_body(request)
        finally:
            _uploads_in_flight[0] -= 1

    async def _live_upload_body(request: Request):
        try:
            form = await request.form()
        except Exception as exc:  # noqa: BLE001 — malformed multipart, missing python-multipart
            return JSONResponse(
                status_code=400, content={"error": f"invalid multipart body: {exc}"}
            )

        events_json = form.get("events")
        metadata_json = form.get("metadata")
        if not isinstance(events_json, str) or not isinstance(metadata_json, str):
            return JSONResponse(
                status_code=400,
                content={"error": "events and metadata form fields are required"},
            )
        if len(events_json) > _MAX_EVENTS_JSON_BYTES:
            return JSONResponse(
                status_code=400, content={"error": "events JSON too large (max 5MB)"}
            )

        try:
            events = _lr_json.loads(events_json)
            metadata = _lr_json.loads(metadata_json)
        except _lr_json.JSONDecodeError:
            return JSONResponse(
                status_code=400, content={"error": "invalid JSON in events or metadata"}
            )
        if not isinstance(events, list) or not events:
            return JSONResponse(
                status_code=400, content={"error": "events must be a non-empty array"}
            )
        if not isinstance(metadata, dict):
            return JSONResponse(
                status_code=400, content={"error": "metadata must be an object"}
            )

        screenshots: list[bytes] = []
        for i in range(_MAX_SCREENSHOTS):
            part = form.get(f"screenshot_{i}")
            if part is None:
                break
            if isinstance(part, str) or not (part.content_type or "").startswith("image/"):
                return JSONResponse(
                    status_code=400, content={"error": f"screenshot_{i} is not an image"}
                )
            blob = await part.read()
            if len(blob) > _MAX_SCREENSHOT_BYTES:
                return JSONResponse(
                    status_code=400,
                    content={"error": f"screenshot_{i} too large (max 2MB per screenshot)"},
                )
            screenshots.append(blob)

        try:
            result = await _live_recorder_service().handle_upload(events, metadata, screenshots)
        except Exception as exc:  # noqa: BLE001 — surface, never 500-with-traceback
            _lr_log.warning("live recorder: upload processing failed", exc_info=True)
            who = getattr(request.state, "device_identity", None)
            if who is not None and getattr(who, "upload_only", False):
                # The extension's credential learns nothing of the daemon's internals; the log has the cause.
                return JSONResponse(status_code=502, content={"error": "processing failed"})
            return JSONResponse(status_code=502, content={"error": f"processing failed: {exc}"})

        if result.get("status") == "draft":
            # Waiting for the owner: Beacon's Drafts list, and the accept route, take it from here.
            await _emit_draft_signal("skill_draft_created", {
                "draft_id": result.get("draft_id"),
                "title": result.get("title"),
                "source": "record_a_skill",
            })
        if result.get("status") == "rejected":
            return JSONResponse(status_code=422, content=result)
        if result.get("status") == "error":
            return JSONResponse(status_code=502, content=result)
        return result

    # Video ingestion trigger (phase 2 producer). Processing a recording
    # takes minutes (frame extraction + per-keyframe VLM digest), so the
    # route starts a background task and returns immediately; the durable
    # output is a skill DRAFT (never skills/auto/ — two-tier trust) plus a
    # skill_draft_created signal when it lands.

    _video_ingest_tasks: set[Any] = set()
    _video_upload_inflight = 0
    _MAX_CONCURRENT_VIDEO_UPLOADS = 4
    _ALLOWED_VIDEO_EXTS = frozenset({".mov", ".mp4", ".mkv", ".webm", ".m4v"})

    def _resolve_video_ingest_cfg() -> tuple[dict[str, Any] | None, Any | None, str | None, JSONResponse | None]:
        cfg = app.state.config if isinstance(app.state.config, dict) else {}
        vi_cfg = (cfg.get("learning", {}) or {}).get("video_ingest", {}) or {}
        if not vi_cfg.get("enabled", False):
            return None, None, None, JSONResponse(
                status_code=503,
                content={"error": "video ingestion disabled "
                                  "(learning.video_ingest.enabled: false)"},
            )
        # No vision_model block: the LOCAL default (the template's llama_cpp on localhost). A hosted one is
        # the owner's explicit config, and is named in the response and the log: keyframes are screen pictures.
        from prometheus.learning.video_ingest.destination import frames_destination, resolve_vision_model

        vision_model_cfg = resolve_vision_model(cfg)
        destination = frames_destination(vision_model_cfg)
        stt_cfg = cfg.get("stt") if isinstance(cfg.get("stt"), dict) else {}
        raw_stt_url = str(stt_cfg.get("url") or stt_cfg.get("base_url") or "").strip() or None
        return vision_model_cfg, destination, raw_stt_url, None

    def _enqueue_video_ingest(
        source: str,
        *,
        vision_model_cfg: dict[str, Any],
        stt_url: str | None,
        force: bool,
        display_source: str | None = None,
        cleanup_path: Path | None = None,
    ) -> None:
        import asyncio as _vi_asyncio

        label = display_source or source

        async def _run_ingestion() -> None:
            from prometheus.learning.cua_trace import CuaTraceConfig
            from prometheus.learning.video_ingest.pipeline import ingest_video_to_skill

            cfg_now = app.state.config if isinstance(app.state.config, dict) else {}
            try:
                outcome = await ingest_video_to_skill(
                    source,
                    vision_model_cfg=vision_model_cfg,
                    stt_url=stt_url,
                    force=force,
                    cua_trace_config=CuaTraceConfig.from_config(cfg_now),
                )
                if outcome.get("status") != "ok":
                    _lr_log.warning(
                        "video ingestion of %s did not produce a draft: %s",
                        label, outcome.get("error") or outcome.get("reason"),
                    )
                    await _emit_draft_signal("video_ingest_failed", {
                        "source": label,
                        "status": outcome.get("status"),
                        "detail": outcome.get("error") or outcome.get("reason") or "",
                    })
                    return

                skill = outcome["skill"]
                sidecar = _skill_draft_store().create(
                    skill["content"],
                    source="video_ingestion",
                    provenance={
                        "video_source": label,
                        "session_dir": outcome.get("session_dir"),
                        "vision_model": {k: v for k, v in vision_model_cfg.items()
                                         if "key" not in k.lower()},
                        "quality_gate": outcome.get("quality_gate"),
                        "digest_stats": outcome.get("digest_stats"),
                        "step_count": skill.get("step_count"),
                        "parameter_count": skill.get("parameter_count"),
                    },
                )
                await _emit_draft_signal("skill_draft_created", {
                    "draft_id": sidecar["draft_id"],
                    "title": sidecar.get("title"),
                    "source": "video_ingestion",
                    "video_source": label,
                })
            finally:
                if cleanup_path is not None:
                    try:
                        cleanup_path.unlink(missing_ok=True)
                    except OSError:
                        pass

        def _on_ingest_done(t: Any) -> None:
            _video_ingest_tasks.discard(t)
            if cleanup_path is not None:
                try:
                    cleanup_path.unlink(missing_ok=True)
                except OSError:
                    pass

        task = _vi_asyncio.create_task(_run_ingestion())
        _video_ingest_tasks.add(task)
        task.add_done_callback(_on_ingest_done)

    @app.post("/api/learning/video-ingest")
    async def video_ingest(body: dict):
        vision_model_cfg, destination, stt_url, err_resp = _resolve_video_ingest_cfg()
        if err_resp is not None or vision_model_cfg is None or destination is None:
            return err_resp

        source = str(body.get("source", "")).strip()
        if not source:
            return JSONResponse(status_code=400, content={"error": "source is required"})
        if destination.hosted:
            _lr_log.warning("video ingestion of %s: keyframes will go to a HOSTED vision model: %s",
                            source, destination.describe())
        force = bool(body.get("force", False))

        _enqueue_video_ingest(
            source,
            vision_model_cfg=vision_model_cfg,
            stt_url=stt_url,
            force=force,
        )
        return {"status": "started", "source": source,
                "frames_go_to": {"kind": destination.kind, "provider": destination.provider,
                                 "model": destination.model, "host": destination.host},
                "note": "a skill draft will appear in /api/learning/skill-drafts "
                        "when processing completes"}

    @app.post("/api/learning/video-ingest/upload", status_code=202)
    async def video_ingest_upload(request: Request):
        """Owner-only multipart upload for remote Beacon Screen Lasso recordings.

        Stages the uploaded video with 0600 permissions inside a 0700 backup-excluded
        folder, runs the same video_ingest pipeline, and unlinks the temp file in finally.
        """
        nonlocal _video_upload_inflight
        refused = _refuse_browser(request)
        if refused is not None:
            return refused

        vision_model_cfg, destination, stt_url, err_resp = _resolve_video_ingest_cfg()
        if err_resp is not None or vision_model_cfg is None or destination is None:
            return err_resp

        if (_video_upload_inflight + len(_video_ingest_tasks)) >= _MAX_CONCURRENT_VIDEO_UPLOADS:
            return JSONResponse(
                status_code=429,
                content={"error": "too many video uploads in flight; try again shortly"},
            )

        _video_upload_inflight += 1
        staged_path: Path | None = None
        enqueued = False
        form: Any = None
        try:
            import re as _vi_re
            from starlette.formparsers import MultiPartException, MultiPartParser

            class _UploadTooLarge(Exception):
                pass

            max_wire_bytes = _MAX_VIDEO_UPLOAD_BODY_BYTES + 64 * 1024

            async def _bounded_stream():
                seen = 0
                async for chunk in request.stream():
                    seen += len(chunk)
                    if seen > max_wire_bytes:
                        raise _UploadTooLarge()
                    yield chunk

            try:
                parser = MultiPartParser(
                    request.headers,
                    _bounded_stream(),
                    max_files=1,
                    max_fields=8,
                    max_part_size=16 * 1024,
                )
                form = await parser.parse()
            except _UploadTooLarge:
                return JSONResponse(
                    status_code=413,
                    content={"error": "video upload too large", "kind": "too_large"},
                )
            except MultiPartException as exc:
                return JSONResponse(status_code=400, content={"error": f"invalid multipart upload: {exc}"})

            upload = form.get("file")
            if upload is None or not hasattr(upload, "read"):
                return JSONResponse(status_code=400, content={"error": "multipart 'file' field is required"})

            raw_candidate = str(getattr(upload, "filename", "") or "recording.mov").replace("\\", "/")
            raw_candidate = _vi_re.sub(r"[\x00-\x1f\x7f]+", "", raw_candidate)
            raw_name = Path(raw_candidate).name or "recording.mov"
            ext = Path(raw_name).suffix.lower()
            if len(raw_name) > 120:
                raw_name = raw_name[: max(1, 120 - len(ext))] + ext
            if ext not in _ALLOWED_VIDEO_EXTS:
                return JSONResponse(
                    status_code=400,
                    content={"error": "unsupported video format (allowed: .mov, .mp4, .mkv, .webm, .m4v)"},
                )
            force = str(form.get("force", "")).strip().lower() in ("1", "true", "yes")

            from prometheus.config.paths import get_data_dir

            stage_dir = get_data_dir() / "video_ingest_uploads"
            stage_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                stage_dir.chmod(0o700)
            except OSError:
                pass
            for marker, text in (
                ("CACHEDIR.TAG", "Signature: 8a477f597d28d172789f06886806bc55\n# Temporary video-ingest upload staging.\n"),
                (".nobackup", "excluded from backups\n"),
            ):
                mp = stage_dir / marker
                if not mp.exists():
                    try:
                        mp.write_text(text, encoding="utf-8")
                        mp.chmod(0o600)
                    except OSError:
                        pass

            import os as _vi_os
            import secrets as _vi_secrets

            staged_path = stage_dir / f"upload-{_vi_secrets.token_hex(12)}{ext}"
            fd = _vi_os.open(str(staged_path), _vi_os.O_WRONLY | _vi_os.O_CREAT | _vi_os.O_EXCL, 0o600)
            total = 0
            try:
                with _vi_os.fdopen(fd, "wb") as out_f:
                    while True:
                        chunk = await upload.read(256 * 1024)
                        if not chunk:
                            break
                        total += len(chunk)
                        if total > _MAX_VIDEO_UPLOAD_BODY_BYTES:
                            return JSONResponse(
                                status_code=413,
                                content={"error": "video upload too large", "kind": "too_large"},
                            )
                        out_f.write(chunk)
            except Exception:
                staged_path.unlink(missing_ok=True)
                raise

            if total == 0:
                staged_path.unlink(missing_ok=True)
                return JSONResponse(status_code=400, content={"error": "uploaded video file is empty"})

            if destination.hosted:
                _lr_log.warning("video ingestion upload of %s: keyframes will go to a HOSTED vision model: %s",
                                raw_name, destination.describe())
            _enqueue_video_ingest(
                str(staged_path),
                vision_model_cfg=vision_model_cfg,
                stt_url=stt_url,
                force=force,
                display_source=raw_name,
                cleanup_path=staged_path,
            )
            enqueued = True
            return {
                "status": "started",
                "source": raw_name,
                "bytes": total,
                "frames_go_to": {
                    "kind": destination.kind,
                    "provider": destination.provider,
                    "model": destination.model,
                    "host": destination.host,
                },
                "note": "a skill draft will appear in /api/learning/skill-drafts "
                        "when processing completes",
            }
        finally:
            if form is not None:
                try:
                    await form.close()
                except Exception:
                    pass
            _video_upload_inflight = max(0, _video_upload_inflight - 1)
            if not enqueued and staged_path is not None:
                try:
                    staged_path.unlink(missing_ok=True)
                except OSError:
                    pass

    # ── Skill drafts (two-tier trust: human review before skills/auto/) ──
    # Vision-derived skills never auto-persist — they land as drafts a
    # human reviews in Beacon (optionally redlining the markdown first).
    # ACCEPT routes the content through LiveRecorderService.persist_content
    # — the same validated SkillCreator write path DOM recordings use — so
    # a reviewed draft gets frontmatter-name validation, the no-overwrite
    # policy, the skill_created signal, and the registry reload for free.
    # REJECT archives to drafts/.rejected/ (curator convention: machine-
    # managed skill files are archived, NEVER deleted).

    _sd_log = _lr_logging.getLogger(__name__)
    _skill_draft_cache: dict[str, Any] = {}

    def _skill_draft_store():
        """Build (once) the SkillDraftStore and expose it on app.state."""
        if "store" in _skill_draft_cache:
            return _skill_draft_cache["store"]
        from prometheus.learning.skill_drafts import SkillDraftStore

        store = SkillDraftStore()
        _skill_draft_cache["store"] = store
        # Other subsystems (e.g. the video-ingestion pipeline) reach the
        # same store through app.state instead of building their own.
        app.state.skill_draft_store = store
        return store

    async def _emit_draft_signal(kind: str, payload: dict) -> None:
        """Best-effort ActivitySignal emission (skill_creator._emit_created_signal pattern)."""
        bus = getattr(app.state, "signal_bus", None)
        if bus is None:
            return
        try:
            from prometheus.sentinel.signals import ActivitySignal

            await bus.emit(ActivitySignal(kind=kind, payload=payload, source="skill_drafts"))
        except Exception:
            _sd_log.debug("skill drafts: signal emission failed", exc_info=True)

    @app.get("/api/learning/skill-drafts")
    async def list_skill_drafts():
        return {"drafts": _skill_draft_store().list()}

    @app.get("/api/learning/skill-drafts/{draft_id}")
    async def get_skill_draft(draft_id: str):
        try:
            content, sidecar = _skill_draft_store().get(draft_id)
        except ValueError:
            return JSONResponse(
                status_code=400, content={"error": f"invalid draft id: {draft_id!r}"}
            )
        except KeyError:
            return JSONResponse(status_code=404, content={"error": f"unknown draft: {draft_id}"})
        return {"draft": sidecar, "content": content}

    @app.post("/api/learning/skill-drafts/{draft_id}/accept")
    async def accept_skill_draft(request: Request, draft_id: str, body: dict | None = None):
        if (refused := _refuse_browser(request)) is not None:
            return refused
        store = _skill_draft_store()
        try:
            content, sidecar = store.get(draft_id)
        except ValueError:
            return JSONResponse(
                status_code=400, content={"error": f"invalid draft id: {draft_id!r}"}
            )
        except KeyError:
            return JSONResponse(status_code=404, content={"error": f"unknown draft: {draft_id}"})

        # Beacon redline: the reviewer may accept an edited version.
        edited = (body or {}).get("content")
        if edited is not None:
            if not isinstance(edited, str) or not edited.strip():
                return JSONResponse(
                    status_code=400,
                    content={"error": "content must be a non-empty string when provided"},
                )
            content = edited
        # WP-X.42: a draft whose name a live skill already has is refused
        # (409) unless the reviewer asks to replace it. It used to be written
        # beside the live skill under a suffixed name, which the registry
        # never serves: "accepted", and nothing changed for the agent.
        replace = (body or {}).get("replace", False)
        if not isinstance(replace, bool):
            return JSONResponse(
                status_code=400,
                content={"error": "replace must be true or false when provided"},
            )

        from prometheus.learning.skill_creator import SkillNameTaken

        source = sidecar.get("source", "unknown")
        service = _live_recorder_service()
        replaced: list[tuple[Path, Path]] = []
        try:
            path = await service.persist_content(
                content, trigger=f"skill draft {draft_id} accepted ({source})",
                on_collision="replace" if replace else "refuse", replaced=replaced,
            )
        except SkillNameTaken as exc:
            files = [f.name for f in exc.files]
            # Served from outside skills/auto/ (a builtin, the user's skills/):
            # never modified; a replace serves this draft instead (WP-X.43).
            elsewhere = [{"source": source, "file": path.name} for source, path in exc.served]
            where = [f"skills/auto/{f}" for f in files] + [
                f"{e['source']} skill {e['file']}" for e in elsewhere]
            return JSONResponse(
                status_code=409,
                content={
                    "error": f"a skill named {exc.name!r} is already served "
                             f"({', '.join(where)}). Accept with {{\"replace\": true}} to "
                             "serve this draft under that name instead (auto copies are "
                             "archived first; builtin and user skills are left as they are), "
                             "or rename the draft.",
                    "conflict": {"skill_name": exc.name, "files": files,
                                 "served_elsewhere": elsewhere},
                },
            )
        if path is None:
            # Validation refused it (a missing frontmatter name:, the quality
            # gate, or dangerous code, WP-X.40) — leave the draft in place so
            # the reviewer can fix and retry.
            return JSONResponse(
                status_code=422,
                content={"error": "persistence rejected the content "
                                  "(missing/invalid frontmatter name:, a quality-gate "
                                  "rejection, or dangerous code — the log says which)"},
            )

        store.remove_accepted(draft_id)
        replaced_out = [{"file": live.name, "archived_as": f"archive/{copy.name}"}
                        for live, copy in replaced]
        await _emit_draft_signal("skill_draft_accepted", {
            "draft_id": draft_id,
            "skill_name": path.stem,
            "skill_path": str(path),
            "replaced": replaced_out,
        })
        return {"status": "accepted", "skill_name": path.stem, "skill_path": str(path),
                "replaced": replaced_out}

    @app.post("/api/learning/skill-drafts/{draft_id}/reject")
    async def reject_skill_draft(request: Request, draft_id: str):
        if (refused := _refuse_browser(request)) is not None:
            return refused
        store = _skill_draft_store()
        try:
            _, sidecar = store.get(draft_id)
            store.reject(draft_id)
        except ValueError:
            return JSONResponse(
                status_code=400, content={"error": f"invalid draft id: {draft_id!r}"}
            )
        except KeyError:
            return JSONResponse(status_code=404, content={"error": f"unknown draft: {draft_id}"})
        # A rejected recording's archive (up to ~32 MB) goes too: only waiting drafts count against the cap, so
        # otherwise every cleared queue would leave its recordings behind.
        provenance = sidecar.get("provenance")
        if sidecar.get("source") == "record_a_skill" and isinstance(provenance, dict):
            try:
                _live_recorder_service().discard_archive(provenance.get("recording_id"))
            except Exception:  # noqa: BLE001 - the draft is already rejected; a stray archive is not an error
                logger.warning("could not remove the archive of rejected draft %s", draft_id, exc_info=True)
        await _emit_draft_signal("skill_draft_rejected", {"draft_id": draft_id})
        return {"status": "rejected", "draft_id": draft_id}

    # ── Approvals ──────────────────────────────────────────────────

    def _scoped_pending(request: Request) -> dict[str, Any] | None:
        """The pending requests THIS caller may see and answer, by id; None for the operator (no restriction).

        A scoped device gets the tool calls raised inside sessions it owns (``PendingAction.session_id``, stamped
        from the run in progress when the request was created) and nothing else: not another device's, not one
        raised by Telegram or a cron job, not one raised outside any run. Its id must be exactly a pending id,
        which also closes the route's other door: the handler builds ``"<scope> <id>"`` for the command parser,
        so an id with a space in it (``always all``) would otherwise be a second argument.
        """
        scope = _scope(request)
        if scope.unrestricted:
            return None
        queue = app.state.approval_queue
        if not queue:
            return {}
        # A device an operator MARKED for computer use is a person (the door's W3 ruling), and a desktop prompt
        # is answered by a person, so it also sees and may answer those (the door still refuses an unmarked
        # device, a lasting scope and a client that cannot show the arguments).
        try:
            person = bool(scope.device_id) and bool(_devices_or_create().computer_allowed(scope.device_id))
        except Exception:  # noqa: BLE001 - fail closed on any doubt
            person = False
        return {a.request_id: a for a in queue.list_pending()
                if (a.session_id and _access.owns(scope, a.session_id))
                or (person and a.task_id is not None)}

    def _not_mine(request: Request, request_id: str) -> JSONResponse | None:
        """The 404 for a scoped caller naming a request that is not one of its own sessions', else None.

        Not yours looks exactly like not there, the way a session that is not yours does. A helper, not inline,
        because ``approve_action`` is pinned (tests/test_api_approve_reports_what_it_did.py) to contain no
        membership test, so that its response flags can never come back to being inferred from the message text.
        """
        mine = _scoped_pending(request)
        if mine is not None and request_id not in mine:
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        return None

    def _no_longer_active(request: Request, request_id: str) -> JSONResponse | None:
        """The 410 for an answer to a request that is not pending any more, else None.

        A late approve or deny acts on nothing, and says why: withdrawn (the worker that asked ended, or the daemon
        went down: the queue's ``finished`` has the reason), already approved, already denied, expired, or no record
        at all (the queue is memory only, so a restart ends every request). ``ok: false`` stays in the body for
        clients that read only that. A scoped caller hears this only about its own conversation's request; anything
        else stays ``_not_mine``'s 404, so not yours still looks exactly like not there. A helper, like ``_not_mine``, because ``approve_action`` is pinned to contain no membership test.
        """
        queue = app.state.approval_queue
        if not queue:
            return None
        ended = getattr(queue, "finished", lambda _rid: None)(request_id)
        if ended is None and request_id in (getattr(queue, "pending", {}) or {}):
            return None                                   # still waiting for an answer
        scope = _scope(request)
        if not scope.unrestricted:
            origin = getattr(queue, "origin_of", lambda _rid: None)(request_id)
            if origin is None or not origin[0] or not _access.owns(scope, origin[0]):
                return None
        resolution, why = ended if ended else (None, "")
        detail = {
            "withdrawn": f"This request is no longer active: it was withdrawn ({why}). Nothing was approved.",
            "approved": "This request is no longer active: it was already approved.",
            "denied": "This request is no longer active: it was already denied.",
            "expired": "This request is no longer active: it expired unanswered.",
        }.get(resolution or "", "This request is no longer active: this daemon has no record of it (it may have "
                                "restarted since it was asked, which ends every request).")
        # The approve route's usual keys too, so a client that parses only those still reads "nothing happened".
        return JSONResponse(status_code=410, content={
            "ok": False, "remembered": False, "grant_id": None, "message": detail, "skipped": 0,
            "error": "no_longer_active", "resolution": resolution, "detail": detail})

    def _scope_refusal(request: Request, action: Any) -> JSONResponse | None:
        """The 403 for a scoped caller approving anything but a desktop prompt, else None.

        A scoped device sees and denies its own sessions' requests and never approves one: only the owner does.
        Whatever sits behind a device token (an upstream app, a relay, a client that read injected text) could
        otherwise sanction the call the gate stopped for the owner to see, in the same breath as it asked for
        it. A desktop prompt is the door's: a device a person marked for computer use answers it, and
        :func:`_desktop_approve_refusal` holds every other credential to that.
        """
        if _scope(request).unrestricted:
            return None
        if action is not None and getattr(action, "task_id", None) is not None:
            return None
        return JSONResponse(status_code=403, content={
            "error": "operator_only",
            "detail": "only the owner approves a tool call; this device may deny its own session's requests, "
                      "and the owner answers the rest from Telegram or their own device"})

    @app.get("/api/approvals")
    async def get_approvals(request: Request):
        queue = app.state.approval_queue
        if not queue:
            return []
        mine = _scoped_pending(request)
        # SPRINT-CONSENT 0e: the payload carries the COMPUTED EXTENT of each
        # scope verb. Beacon renders this field; Telegram formats the same
        # dict into prose. Neither re-derives it — ``prospective_extents``
        # calls the same ``derive_grant`` the approval path will call, so the
        # description an operator consents to and the grant they get cannot
        # drift (Standing-Principles §17).
        #
        # An empty ``extents`` is meaningful, not missing: it means the
        # request carries no describable target, so no remembered grant is on
        # offer and the UI must not present one.
        # One serializer, THREE consumers — REST (here), the WS signal, and
        # APNs fan-out (see ApprovalQueue.serialize_pending):
        # the WS ``approval_pending`` signal returns the SAME dict, so the REST
        # list and the push frame cannot drift. Provenance of the fields lives
        # on the serializer's docstring, where it is actually used.
        items = [queue.serialize_pending(a) for a in queue.list_pending()
                 if mine is None or a.request_id in mine]
        if mine is not None:
            for item in items:
                item.pop("card", None)
        return items

    @app.post("/api/approvals/{request_id}/approve")
    async def approve_action(
        request_id: str, request: Request, body: dict | None = None,
    ):
        """Approve a pending request.

        Body (optional): ``{"scope": <verb>}`` where <verb> is one of
        ``approve_verbs()`` — currently "once", "until-restart", "always",
        and the widening forms "until-restart here" / "always here". Parity
        with the chat-gateway verbs.

        Returns ``{ok, remembered, grant_id, message}``:

        * ``ok`` — the request was found and answered.
        * ``remembered`` — ``gate.add_grant`` RAN. A non-"once" scope does
          NOT imply this: rule 4 approves once and remembers nothing when the
          extent cannot be described, and a payload-bearing desktop action is
          unrememberable by construction. Both are successes, so both still
          return ``ok: true`` — which is exactly why the two facts cannot
          share one flag.
        * ``grant_id`` — the new grant's revoke handle, or null.

        Do not restate the verb list as a literal here. This docstring went
        on naming the pre-#232 vocabulary — once, the long-gone middle verb,
        and always — after #232 renamed that middle verb to until-restart,
        precisely because there is one gate per process and ``_grants`` is
        never cleared, so it never meant a session. The code below was
        correct and the prose was not, which is the same defect as
        checker.py's ``evaluate`` docstring in #235: a reader auditing the
        API learns the wrong contract from the code itself.
        """
        queue = app.state.approval_queue
        if not queue:
            return JSONResponse(status_code=404, content={"error": "approval queue not enabled"})
        # ONE request id, and nothing else (2026-11-13): the approve path used to build chat-command text from this
        # segment, so "all" answered every pending request. A client acts on exactly the request it shows; several at
        # once is a chat command, not offered over REST. Anything that is not an id the queues mint is a 404, before
        # anything reads it.
        from prometheus.permissions.approval_queue import is_request_id as _is_request_id

        if not _is_request_id(request_id):
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        # A request that has ended (a worker that asked is gone, it was answered, it expired) is a 410 that acts on
        # nothing. Before ownership: _no_longer_active keeps the 404 for a request that is not the caller's own.
        if (refusal := _no_longer_active(request, request_id)) is not None:
            return refusal
        # A scoped device answers only the calls of its own sessions (web/route_access.py). Ownership comes
        # first, so a request that is not its own is a 404 whatever else is wrong with the call.
        if (refusal := _not_mine(request, request_id)) is not None:
            return refusal
        # SPRINT-CONSENT: validated through the ONE definition, not a second
        # hand-written list. The previous literal tuple here asserted the
        # pre-#232 verbs and 400'd "until-restart" and "always here" — the
        # exact vocabulary the prompt was offering — so Beacon could not opt
        # into the directory grant. Found live, by an outcome check.
        from prometheus.permissions.approval_queue import (
            approve_verbs, normalise_scope)

        scope = normalise_scope((body or {}).get("scope", "once"))
        if scope is None:
            return JSONResponse(
                status_code=400,
                content={"error": f"scope must be one of {list(approve_verbs())}"},
            )
        from prometheus.gateway import commands as _cmds

        _pending = getattr(queue, "pending", {}) or {}
        _desk = _pending.get(request_id)
        # Approving is the owner's: a scoped device is refused (403) whatever the scope, and nothing was approved.
        if (refusal := _scope_refusal(request, _desk)) is not None:
            return refusal
        # A DESKTOP TASK'S PROMPT (computer-use v1.1): approve-once, only a
        # person, and only a client that can SHOW what it approves.
        if _desk is not None and getattr(_desk, "task_id", None) is not None:
            refusal = _desktop_approve_refusal(request, _desk, scope)
            if refusal is not None:
                return refusal
        # Any approve-once request (a spawned worker's, PR-6) refuses a lasting
        # scope by name, rather than approving once and remembering nothing.
        if _desk is not None and getattr(_desk, "once_only", False) and scope != "once":
            return JSONResponse(status_code=409, content={
                "error": "This request can only be approved once.", "code": "once_only"})
        # A WORKER'S REQUEST is a person's to answer (#720): the owner's device
        # (a scoped device was refused above, even the one whose conversation it
        # is). Never the API token: a worker's model shell can reach it.
        if _desk is not None and getattr(_desk, "worker_task_id", None) is not None:
            refusal = _worker_approve_refusal(request)
            if refusal is not None:
                return refusal

        arg_text = request_id if scope == "once" else f"{scope} {request_id}"
        # STRUCTURED, NOT INFERRED FROM THE PROSE. This was
        # `ok = not text.startswith("No pending request")`, which reported
        # success in three distinct situations where nothing was remembered or
        # nothing happened at all: an `always` whose extent could not be
        # described (rule 4), an `always` on a queue with no gate attached,
        # and an approve against an EMPTY queue ("No pending approval
        # requests." does not match that prefix). None of it was visible to
        # any client, because neither Beacon reads `message` on a 200 —
        # beacon-desktop's resolveApproval is Promise<void> and parses the
        # body only on the HTTP-error path, and beacon-ios decodes {ok} alone,
        # discards it, and labels the row from the scope the operator ASKED
        # for. See ApproveOutcome for why this is a shape and not a wording.
        # WHO answered — the credential the auth middleware resolved: a
        # device, the API token, or none at all (open mode). Recorded, never
        # refused, in this step (W4, docs/design/approver-credential.md).
        from prometheus.permissions import approver as _approver

        outcome = await _cmds.approve_detail(
            queue, arg_text, by=_approver.from_request(request))
        return {
            "ok": outcome.resolved,
            "remembered": outcome.remembered,
            "grant_id": outcome.grant_id,
            "message": outcome.message,
            # Always 0 on this route (one id answers one request and skips nothing); kept for a client that reads it.
            "skipped": outcome.skipped,
        }

    def _worker_approve_refusal(request: Request):
        """Why a worker's request may not be approved by THIS request, or None.

        Only a device token is a person's here. The API token is not: a model
        can read it (its parent's environment, a plain file). An open daemon
        cannot tell a person from a model at all. Unlike a desktop prompt it
        needs no computer-use mark, and computer use may be off.
        """
        from prometheus.permissions import approver as _approver

        by = _approver.from_request(request)
        if by.kind == _approver.DEVICE:
            return None
        why = ("the API token cannot do this: a model can read it"
               if by.kind == _approver.GLOBAL_TOKEN else
               "no API token is configured, so no caller can be told apart from a model")
        return JSONResponse(status_code=401, content={
            "error": f"Only a person may approve a worker's request: {why}. "
                     "Answer it from Beacon or the chat it came from.",
            "code": "not_a_person"})

    def _desktop_approve_refusal(request: Request, action: Any, scope: str):
        """Why a desktop prompt may not be approved by THIS request, or None.

        * scope: once only — the binding is the lasting consent (W2);
        * credential: a person's (W3) — the API token gets 401;
        * client: an iOS build that cannot show the arguments may not approve
          one that carries them (the text to be typed) — 409, "open it on
          desktop or Telegram". Builds that can say so in X-Beacon-Caps.
        """
        from prometheus.permissions import approver as _approver

        if scope != "once":
            return JSONResponse(status_code=409, content={
                "error": "A desktop request can only be approved once.",
                "code": "once_only"})
        runner = getattr(app.state, "computer_runner", None)
        people = getattr(runner, "people", None)
        by = _approver.from_request(request)
        if people is None:
            return JSONResponse(status_code=401, content={
                "error": "Computer use is off; nobody may approve this.",
                "code": "not_a_person"})
        ok, why = people.check(by)
        if not ok:
            return JSONResponse(status_code=401, content={
                "error": f"Only a person may approve a desktop request: {why}.",
                "code": "not_a_person"})
        identity = getattr(request.state, "device_identity", None)
        platform = ""
        if identity is not None and not getattr(identity, "is_global", False):
            try:
                row = next((d for d in _devices_or_create().list_devices()
                            if d.id == identity.id), None)
                platform = (row.platform if row is not None else "") or ""
            except Exception:  # noqa: BLE001
                platform = ""
        caps = {c.strip().lower() for c in
                request.headers.get("x-beacon-caps", "").split(",")}
        if (platform == "ios" and action.arguments
                and "approval-arguments" not in caps):
            return JSONResponse(status_code=409, content={
                "error": ("This build cannot show what it would approve "
                          "(the text to be typed) — open it on desktop or "
                          "Telegram."),
                "code": "cannot_show_arguments"})
        return None

    @app.get("/api/approvals/grants")
    async def list_grants():
        """Remembered approval grants — parity with the /grants verb."""
        queue = app.state.approval_queue
        if not queue:
            return []

        gate = getattr(queue, "_security_gate", None)
        if gate is None:
            return []
        return [
            {
                "kind": g.kind,
                "value": g.value,
                "tool": g.tool_name,
                "scope": g.scope,
                # The handle DELETE takes, and the same rendered extent the
                # approval prompt showed — so a grant is identifiable and
                # revocable from the surface that lists it.
                "id": g.grant_id,
                "created_at": g.created_at,
                "request_id": g.request_id,
                "describes": g.describe(),
                "run_mode": getattr(g, "run_mode", "attended") or "attended",
                "applies_to_unattended": (getattr(g, "run_mode", "attended") or "attended") == "unattended",
                **({"bot_id": g.bot_id} if getattr(g, "bot_id", None) else {}),
            }
            for g in gate.list_grants()
        ]

    @app.delete("/api/approvals/grants/{grant_id}")
    async def revoke_grant(grant_id: str):
        """Revoke a remembered grant — parity with the /revoke verb.

        SPRINT-CONSENT Phase 2. Without this, ``remove_grant`` existed and was
        unreachable from every surface: the write-only shape this sprint
        exists to fix, reproduced one level up. Clears memory AND the
        persisted config entry.
        """
        queue = app.state.approval_queue
        if not queue:
            return JSONResponse(
                status_code=404, content={"error": "approval queue not enabled"}
            )
        gate = getattr(queue, "_security_gate", None)
        if gate is None:
            return JSONResponse(
                status_code=404, content={"error": "no security gate attached"}
            )
        match = next(
            (g for g in gate.list_grants() if g.grant_id == grant_id), None
        )
        if match is None:
            return JSONResponse(
                status_code=404,
                content={"error": f"no grant with id {grant_id}"},
            )
        described = match.describe()
        if not gate.remove_grant(grant_id):
            return JSONResponse(
                status_code=500, content={"error": "revoke failed"}
            )
        return {"ok": True, "id": grant_id, "revoked": described}

    # Registered AFTER ``/api/approvals/grants``: routes match in order, so "grants" keeps its own handler.
    @app.get("/api/approvals/{request_id}")
    async def get_approval(request_id: str, request: Request):
        """One request by id (Beacon iOS "Piece 16b"): a notification opened later can tell whether it is live.

        ``200`` with the ``serialize_pending`` dict while pending (the list's entry, byte for byte); ``410`` with
        ``resolution`` and ``detail`` once it has ended (``_no_longer_active``, the approve route's own answer);
        ``404`` when it is not the caller's or this daemon has no record of it. Not the approve route's "no record
        is a 410": a read has nothing to act on, and "never raised here" is what a phone paired with several
        daemons needs to hear. Same ownership rule and order as approve: a scoped device hears only about its own
        sessions' requests, and anything else is the same 404 as "never existed".
        """
        queue = app.state.approval_queue
        if not queue or request_id == "all":
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        pending = (getattr(queue, "pending", {}) or {}).get(request_id)
        ended = getattr(queue, "finished", lambda _rid: None)(request_id)
        if ended is not None:
            if (refusal := _no_longer_active(request, request_id)) is not None:
                return refusal
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        if pending is None:
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        if (refusal := _not_mine(request, request_id)) is not None:
            return refusal
        item = queue.serialize_pending(pending)
        if _scoped_pending(request) is not None:
            item.pop("card", None)
        return item

    @app.post("/api/approvals/{request_id}/deny")
    async def deny_action(request_id: str, request: Request):
        queue = app.state.approval_queue
        if not queue:
            return JSONResponse(status_code=404, content={"error": "approval queue not enabled"})
        # ONE request id, and nothing else (2026-11-13): the approve path used to build chat-command text from this
        # segment, so "all" answered every pending request. A client acts on exactly the request it shows; several at
        # once is a chat command, not offered over REST. Anything that is not an id the queues mint is a 404, before
        # anything reads it.
        from prometheus.permissions.approval_queue import is_request_id as _is_request_id

        if not _is_request_id(request_id):
            return JSONResponse(status_code=404, content={"error": "unknown request"})
        if (refusal := _no_longer_active(request, request_id)) is not None:
            return refusal
        if (refusal := _not_mine(request, request_id)) is not None:
            return refusal
        from prometheus.permissions import approver as _approver

        ok = await queue.deny(request_id, by=_approver.from_request(request))
        return {"ok": ok}

    # ── Chat ───────────────────────────────────────────────────────

    @app.post("/api/chat")
    async def post_chat(body: dict, request: Request):
        """Send a message to the agent and wait for the reply.

        The synchronous sibling of ``/api/chat/send``: it runs the turn
        through ``AgentLoop.run_async``, as Telegram does, and returns the
        text instead of streaming it over the bridge. Both routes start from
        the same system prompt (see below).

        Named for its route. It was a second `send_chat` 3000 lines below the
        `/api/chat/send` handler of the same name: both routes worked, because
        FastAPI holds its own reference from the decorator, but the module-level
        name resolved to whichever came last. Renamed while wiring the lint
        gate (ruff F811).

        ``content`` is text. It may also be a list of text and picture parts;
        no picture is read here, so the model gets a note that it did not see
        one and the reply says so in ``notices``.
        """
        # Paused (engine/pause.py): nothing new runs, and the message is not kept to run on resume.
        if (refusal := paused_response(request)) is not None:
            return refusal
        session_id = body.get("session_id", "")
        content = body.get("content", "")
        if not session_id or not content:
            return JSONResponse(status_code=400, content={"error": "session_id and content required"})
        from prometheus.gateway.unseen_pictures import API_CHAT, text_and_pictures, unseen_note, unseen_notice

        parsed = text_and_pictures(content)
        if parsed is None:
            return JSONResponse(status_code=400, content={
                "error": "content must be a string, or a list of text and picture parts"})
        content, pictures = parsed
        notices: dict[str, list[str]] = {}
        if pictures:
            content = f"{unseen_note(API_CHAT, count=pictures)}\n{content}".strip()
            notices = {"notices": [unseen_notice(API_CHAT, count=pictures)]}
        elif not content:
            return JSONResponse(status_code=400, content={"error": "session_id and content required"})
        from prometheus.memory.session_kind import is_bot_session as _is_bot_session

        if _is_bot_session(str(session_id).strip()):
            if not _scope(request).unrestricted:
                return JSONResponse(
                    status_code=403,
                    content={"error": "operator_only", "detail": "bot sessions are owner-only"},
                )
            return JSONResponse(
                status_code=400,
                content={
                    "error": "bot sessions must use POST /api/bots/{bot_id}/run or POST /api/chat/send",
                },
            )
        # Headers for named MCP servers, for THIS turn only (a caller's user-bound
        # token for its own tool server). Checked before anything runs: one that
        # cannot be delivered is refused, never dropped. Never stored or logged.
        turn_headers = None
        if body.get("mcp_headers") is not None:
            _mcp = getattr(app.state, "mcp_runtime", None)
            if _mcp is None:
                return JSONResponse(status_code=400, content={
                    "error": "mcp_headers given, but no MCP servers are connected"})
            try:
                turn_headers = _mcp.check_turn_headers(body["mcp_headers"])
            except ValueError as exc:
                return JSONResponse(status_code=400, content={"error": str(exc)})
        # Device scoping. This route keeps its conversation under web:<id> — that
        # is the session a device must own, whatever it called the id. Refused
        # before anything else is checked; claimed only where the session is used.
        _web_sid = f"web:{session_id}"
        if not _access.may_use(_scope(request), _web_sid):
            return _unknown_session()
        if not agent_loop:
            return JSONResponse(status_code=503, content={"error": "agent loop not available"})
        if not session_mgr:
            return JSONResponse(status_code=503, content={"error": "session manager not available"})
        # The daemon's runtime prompt (SOUL.md, AGENTS.md, environment,
        # skills, project files, the "# Memory" section), read from the shared
        # web LoopContext that /api/chat/send runs on, so the two routes start
        # from one prompt. This used to be `config["gateway"]["system_prompt"]`
        # (a placeholder in the shipped template), or failing that the CLI's
        # last-resort one-liner: the model got none of the runtime prompt.
        # No bridge, no prompt: refuse rather than invent one.
        _bridge = getattr(app.state, "ws_bridge", None)
        system_prompt = getattr(getattr(_bridge, "loop_context", None), "system_prompt", None)
        if not system_prompt:
            return JSONResponse(
                status_code=503,
                content={"error": "system prompt unavailable — ws_bridge not wired"},
            )

        if not _access.admit(_scope(request), _web_sid):
            return _unknown_session()
        # Restore a cold session's recent conversation first, as every send
        # path does, or the model answers blind after a restart.
        if hasattr(session_mgr, "rehydrate_if_cold"):
            session_mgr.rehydrate_if_cold(f"web:{session_id}")
        session = session_mgr.get_or_create(f"web:{session_id}")
        # Telemetry v2 outcomes (WP-X.54 T-4): the user's signal on the turn
        # before this message, under the id the turn is recorded as (web:<id>,
        # record_session_id below). Queued; never raises.
        from prometheus.sentinel import activity
        from prometheus.telemetry import outcomes

        # WP-X.56: a person is using Prometheus. The heartbeat ends idle on
        # its next tick, so AutoDream pauses. Never raises.
        activity.note_user_activity()
        outcomes.note_user_message(f"web:{session_id}", content)
        # A scoped device is not the owner: its message is marked as its own, so it teaches nothing.
        from prometheus.engine.messages import SCOPED_DEVICE_AUTHOR
        _identity = getattr(request.state, "device_identity", None)
        _scoped = _identity is not None and not getattr(_identity, "is_operator", False)
        # The turn's voice origin, from the credential only, exactly as POST /api/chat/send derives it: a device the
        # operator marked as a voice node runs under that origin's held capability profile on EVERY route, this one
        # included. An unmarked scoped device and the operator are unchanged. A mark that cannot be read runs nothing.
        _voice_held = None
        if _scoped:
            from prometheus.permissions.origins import capability_profile, origin_for_identity
            try:
                _origin = origin_for_identity(_identity, marked_origin=_devices_or_create().device_origin(_identity.id))
            except Exception:  # noqa: BLE001 - unreadable mark: never run the turn without its hold
                logger.warning("api/chat: a device's voice origin could not be read; nothing was run", exc_info=True)
                return JSONResponse(status_code=503, content={"error": "unavailable",
                                                              "detail": "this device's settings could not be read"})
            _voice_held = capability_profile(_origin) if _origin else None
        session.add_user_message(content, **({"author": SCOPED_DEVICE_AUTHOR} if _scoped else {}))
        # pre_len AFTER the user append — the index in result.messages where
        # the loop's new content starts, same as every gateway adapter. The
        # old ``len(...) - 1`` here re-included the user turn: re-appended in
        # memory and re-persisted to LCM every call (the duplicate user rows
        # the 2026-08-11 survey found on web: sessions).
        pre_len = len(session.get_messages())

        from prometheus.engine.agent_loop import MaxTurnsExhausted
        from prometheus.engine.tool_context import turn_mcp_headers


        try:
            # NO `tools=` ARGUMENT. This line used to read
            #
            #     tools=app.state.skill_registry.list_schemas() if ... else None
            #
            # and `SkillRegistry` has no `list_schemas` — that is a
            # `ToolRegistry` method. Every request to this route died on
            # `AttributeError: 'SkillRegistry' object has no attribute
            # 'list_schemas'` before reaching the model, from 2026-06-27 (#71)
            # until this change. Two registries confused at one call site,
            # copied from `gateway/discord.py` where `self.tool_registry` is
            # the right object.
            #
            # The argument is REMOVED rather than corrected, because
            # `run_async` accepts `tools` and NEVER READS IT — it is in the
            # signature and nowhere else in the body. The loop resolves its own
            # catalog from `context.tool_loader` / `context.tool_registry`
            # (agent_loop.py ~1100), which is exactly why `/api/chat/send` and
            # every gateway adapter work. Passing the "right" registry here
            # would have been a no-op that read like a fix and taught the next
            # reader that this route selects its own tools. It does not.
            with turn_mcp_headers(turn_headers):
                # A task of its own, so a pause can cancel this turn (and only it): engine/pause.py.
                result = await pause_state.run_as_turn(agent_loop.run_async(
                    system_prompt=system_prompt,
                    messages=session.get_messages(),
                    # RECORD-ONLY (WP-X.21 T4): the telemetry rows name the
                    # conversation this turn is persisted under. NOT session_id:
                    # that would change the permission origin and the router's
                    # override lookup for this route, which stays 'system'.
                    record_session_id=f"web:{session_id}",
                    surface="rest",
                    **({"held_profile": _voice_held} if _voice_held is not None else {}),
                ))
            session.add_result_messages(result.messages, pre_len)
            reply = {
                "text": result.text,
                "turns": result.turns,
                "usage": {
                    "input_tokens": result.usage.input_tokens,
                    "output_tokens": result.usage.output_tokens,
                },
                **notices,
            }
            # The model that answered, which a fallback makes differ from the configured one.
            # Omitted, not null, when no model answered (an ending the loop wrote itself).
            served_by = getattr(result, "served_model", None)
            if served_by:
                reply["served_by"] = served_by
            return reply
        except pause_state.Paused:
            return paused_response(request) or JSONResponse(status_code=423, content={"error": "paused"})
        except MaxTurnsExhausted as cap:
        # #774: a turn that hit its round cap kept its work — save it, never
        # roll it back. run_async handed the loop a COPY of the session list,
        # so the turn is on the exception, not on the session.
            session.add_result_messages(cap.messages, pre_len)
            return {
                "text": cap.notice,
                "stop_reason": "max_turns_exhausted",
                "max_turns": cap.max_turns,
                **notices,
            }
        except Exception as exc:
            from prometheus.api.turn_errors import (
                KIND_RATE_LIMIT,
                KIND_TIMEOUT,
                classify_turn_error,
                quota_headers,
            )

            # Never return 401/402/400 for an UPSTREAM provider failure: clients like
            # Beacon treat a plain 401 from Prometheus as "your Prometheus key is wrong".
            # Match /v1/chat/completions: 429 on rate_limit, 504 on timeout, 502 on every
            # other upstream/turn failure, with the classified `kind` in the body.
            err = classify_turn_error(exc)
            kind = err.get("kind") or "unknown"
            if kind == KIND_RATE_LIMIT:
                http_status = 429
            elif kind == KIND_TIMEOUT:
                http_status = 504
            else:
                http_status = 502
            payload: dict[str, Any] = {
                "error": err.get("message") or "turn failed",
                "kind": kind,
                "provider": err.get("provider"),
                "hint": err.get("hint"),
            }
            resp_headers: dict[str, str] = {}
            q_hdrs = quota_headers(getattr(exc, "response", None))
            if "retry-after" in q_hdrs:
                payload["retry_after"] = q_hdrs["retry-after"]
                resp_headers["Retry-After"] = q_hdrs["retry-after"]
            return JSONResponse(status_code=http_status, content=payload, headers=resp_headers)

    # ── Benchmarks (placeholder) ────────────────────────────────────

    @app.post("/api/benchmarks/run")
    async def run_benchmarks(body: dict | None = None):
        return {"status": "not_implemented", "message": "Benchmark runner not yet wired"}

    # ── Coding mode (SPRINT-coding-mode v2) — Beacon/API reachability ──
    #
    # POST launches one sandboxed iterate-to-green run as a managed task
    # (durable in tasks.db, SecurityGate-vetted at launch, completion
    # notification via the existing task_completed/task_failed signal
    # path). GET inspects it. The JSON run report is the task's output.

    # ── Model REST (Sprint B / Piece 1) — expose the EXISTING per-session
    # ModelRouter override engine over the bearer-authed /api/* surface. NO engine
    # change: these call set_override / clear_override / get_override_for_session
    # only. Clients choose a preset KEY from GET /api/models; the daemon maps the key
    # → a vetted preset config (never a raw client-supplied provider config). The
    # "local" key clears the override → back to the configured primary.
    from prometheus.router.model_router import (
        MODEL_KEY_SEPARATOR as _MODEL_SEP,
        OVERRIDE_PRESETS as _OVERRIDE_PRESETS,
        _RESERVED_NO_OVERRIDE_SESSION_IDS as _RESERVED_SESSIONS,
        resolve_model_choices as _resolve_choices,
        resolve_model_target as _resolve_model_target,
        resolve_slash_command_target as _resolve_preset,
    )

    _LOCAL_MODEL_KEY = "local"
    # Labels are single-sourced with the provider-keys catalog (MODELS KEYS UI
    # sprint) so /api/models and /api/providers/keys never disagree on names.
    from prometheus.providers.key_catalog import PRESET_LABELS as _PRESET_LABELS

    def _backend_health(name: str) -> dict[str, Any] | None:
        """The registry's last probe of *name*, trimmed to what a row badge needs.
        None when no registry is wired (the row then carries no health claim)."""
        reg = _registry()
        if reg is None:
            return None
        snap = reg.snapshot().get(name)
        if snap is None:
            return None
        return {k: snap[k] for k in ("ok", "probed", "stale", "n_ctx", "latency_ms", "error", "changed_at", "probed_at")}

    def _primary_supports_vision() -> bool:
        """The boot provider's detected vision capability — the SAME object the
        WebSocket gate reads (`bridge.loop_context.provider`), so /api/models and
        an actual image upload answer from one attribute."""
        from prometheus.providers.registry import provider_supports_vision

        bridge = getattr(app.state, "ws_bridge", None)
        loop_ctx = getattr(bridge, "loop_context", None)
        return provider_supports_vision(getattr(loop_ctx, "provider", None))

    def _model_catalog() -> list[dict]:
        # Configured primary (key "local" → clear_override) + each vetted cloud preset.
        # `available`/`auth` are presence-only (credential_status: subscription
        # store or api-key env var, subscription preferred — no network, mirrors
        # registry precedence) — never the secret value, never the env-var name.
        # `auth` is "subscription" | "api_key" | None: which credential the
        # provider would actually use, so UIs can say how it's connected.
        from prometheus.providers.credentials import credential_status

        from prometheus.providers.backends import ENGINE_NAMES, _short_model

        primary_model = config.get("model", {}).get("model", "unknown")
        primary_provider = config.get("model", {}).get("provider", "local")
        # The primary as the registry last saw it (list_models re-probes it first when stale). Reachability, the
        # model it serves and its path come from that probe, as for the backend rows; a primary the registry does not
        # probe (no registry, or a cloud primary) has no health to go by and stays available.
        reg = _registry()
        st = reg.status(_LOCAL_MODEL_KEY) if reg is not None else None
        probed = st if st is not None and st.probed else None
        served = (probed.model_path or probed.model) if probed is not None else None
        engine = ENGINE_NAMES.get(primary_provider) or _PRESET_LABELS.get(primary_provider) or primary_provider
        catalog = [{
            "key": _LOCAL_MODEL_KEY,
            "label": f"{engine} · {_short_model(served or primary_model) or '?'}",
            "detail": probed.model_path if probed is not None else None,
            "provider": primary_provider,
            "model": primary_model, "is_default": True,
            "available": bool(probed.ok) if probed is not None else True,
            "auth": None,
            # DETECTED, never asserted. This flag gates the image-block path, and
            # the value is the boot provider's own `supports_vision` — the mmproj
            # probe for llama.cpp — read through the same predicate the WebSocket
            # gate uses, so the row and the turn cannot disagree. It sat here as a
            # literal False for a release cycle while the daemon logged "Vision:
            # enabled (multimodal)" (#387). No bridge (web-only boots, tests) →
            # no provider → False, by absence.
            "vision": _primary_supports_vision(),
            "backend": _LOCAL_MODEL_KEY,
            "health": _backend_health(_LOCAL_MODEL_KEY),
        }]
        # One row per configured local backend (× its vetted models for ollama),
        # from the registry — the same table the router resolves against, so a
        # row here IS a switch target and nothing here is a second opinion.
        # `available` answers the question that varies for a backend —
        # reachability — where the cloud rows answer "credential present";
        # `health` carries the probe so a client can say WHY. `vision` is the
        # probe's detected flag (absent → False), never a declared one.
        reg = _registry()
        if reg is not None:
            for spec in reg.specs():
                if spec.is_primary:
                    continue
                st = reg.status(spec.name)
                health = _backend_health(spec.name)
                served = (st.model if st is not None else None) or spec.model
                choices = spec.models or ((served,) if served else ())
                from prometheus.providers.backends import _short_model
                for idx, model in enumerate(choices or (None,)):
                    is_default_model = idx == 0
                    catalog.append({
                        "key": spec.name if is_default_model else f"{spec.name}{_MODEL_SEP}{model}",
                        "label": f"{spec.name} · {_short_model(model) or '?'}",
                        "provider": spec.provider,
                        "model": model,
                        "is_default": False,
                        "available": bool(st is not None and st.ok),
                        "auth": None,
                        "vision": bool(st is not None and st.ok and st.vision is True),
                        "backend": spec.name,
                        "health": health,
                        "detail": (st.model_path if st is not None else None),
                    })
        for key in _OVERRIDE_PRESETS:
            # Resolve through the SAME path the /claude slash command uses, so REST and
            # Telegram agree: user slash_commands.<key> config merged over the preset.
            preset = _resolve_preset(key, config) or _OVERRIDE_PRESETS[key]
            cred = credential_status(
                preset.get("provider", ""), preset.get("api_key_env", "")
            )
            base_label = _PRESET_LABELS.get(key, key)
            # One catalog row per selectable model. The DEFAULT model keeps the
            # bare preset key ("qwen") so every existing client and stored
            # override keeps working; alternates get "qwen:<model>". Labels
            # carry the model only when there is a choice to make, so
            # single-model providers render exactly as they did before.
            choices = _resolve_choices(key, config) or (preset.get("model", "unknown"),)
            multi = len(choices) > 1
            from prometheus.web import model_choices as _mc
            for model in choices:
                is_default_model = model == preset.get("model")
                row: dict[str, Any] = {
                    "key": key if is_default_model else f"{key}{_MODEL_SEP}{model}",
                    "label": f"{base_label} · {model}" if multi else base_label,
                    "provider": preset.get("provider", "unknown"),
                    "model": model,
                    "is_default": False,
                    "available": cred["mode"] is not None,
                    "auth": cred["mode"],
                    # Declared per preset, ABSENT MEANS FALSE. A client must never
                    # infer this from the model name: the heuristic gets the next
                    # model that breaks the naming convention wrong, and the failure
                    # mode is a picture silently dropped on the way to a text-only
                    # model. Absence-is-not-permission, same posture as
                    # telegram_enabled.
                    "vision": bool(preset.get("vision", False)),
                }
                if _mc.is_removable(key, model, config):
                    row["removable"] = True
                catalog.append(row)
        return catalog

    def _effective_model(router: Any, session_id: str) -> dict:
        catalog = _model_catalog()
        override = router.get_override_for_session(session_id)
        if override is not None:
            cfg = override.provider_config or {}
            prov, mdl = cfg.get("provider"), cfg.get("model")
            backend = cfg.get("backend")
            if backend:
                rows = [o for o in catalog if o.get("backend") == backend]
                exact = [o for o in rows if o["model"] == mdl]
                if exact:
                    return exact[0]
                if rows:
                    # The served model moved under the override (llama-server
                    # restarted onto another GGUF): report the backend's row with
                    # the model the override actually names.
                    return {**rows[0], "model": mdl, "label": f"{backend} · {mdl}"}
            for opt in catalog:
                if not opt["is_default"] and opt["provider"] == prov and opt["model"] == mdl:
                    return opt
            # A config-customized override (e.g. a Telegram /claude with a user
            # slash_commands block) matching no catalog preset — report it honestly.
            from prometheus.providers.credentials import credential_status
            return {"key": "custom", "label": mdl or "custom", "provider": prov,
                    "model": mdl, "is_default": False, "available": True,
                    "auth": credential_status(prov or "", cfg.get("api_key_env", ""))["mode"]}
        return next(o for o in catalog if o["is_default"])

    # ── Backends (the registry + owner-only backend_settings CRUD) ───
    from prometheus.web.backends_routes import register_backends_routes

    register_backends_routes(app, config=config, get_registry=_registry)

    # Does a model think before it answers? One setting per server, used from the next message on.
    from prometheus.web.thinking_routes import register_thinking_routes

    register_thinking_routes(app, config=config, get_registry=_registry, auth_on=lambda: bool(_api_token))

    # ── Integrations: the desktop driver ──────────────────────────────
    #
    # GET probes through the TTL, POST /probe forces — the /api/backends
    # pattern. Both are bounded by the integration's probe timeout and record
    # failures rather than raising. 503 when the daemon booted without one;
    # a DISABLED integration answers 200 with state "disabled" and probes
    # nothing.

    def _computer_integration() -> Any | None:
        return getattr(app.state, "computer_integration", None)

    @app.get("/api/integrations/computer")
    async def computer_integration_status(refresh: int = 0):
        integration = _computer_integration()
        if integration is None:
            return JSONResponse(status_code=503, content={
                "error": "computer-use integration unavailable — the daemon "
                         "booted without one"})
        return await integration.probe(force=bool(refresh))

    @app.post("/api/integrations/computer/probe")
    async def computer_integration_probe():
        integration = _computer_integration()
        if integration is None:
            return JSONResponse(status_code=503, content={
                "error": "computer-use integration unavailable — the daemon "
                         "booted without one"})
        return await integration.probe(force=True)

    # ── the door: computer-use v1.1 PR 5 (design §5.1, §5.2.3) ────────────
    #
    # Starting a task, binding an app and marking a device need a PERSON's
    # credential: an enrolled device a person marked for computer use. The
    # API token gets 401 on every one of them (W3) — a model can read it.
    # Stopping, unbinding and reading status are never refused: they can only
    # end or describe something. Off (no runner) → 404 everywhere.

    def _door_runner():
        runner = getattr(app.state, "computer_runner", None)
        if runner is None:
            return None, JSONResponse(status_code=404, content={
                "error": "computer_use_off",
                "detail": "Computer use is off on this daemon."})
        return runner, None

    def _door_person(request: Request, runner: Any):
        from prometheus.permissions import approver as _approver

        by = _approver.from_request(request)
        ok, why = runner.people.check(by)
        if not ok:
            return by, JSONResponse(status_code=401, content={
                "error": "not_a_person", "detail": f"Only a person may: {why}."})
        return by, None

    def _door_refusal(exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=getattr(exc, "status", 400),
                            content=exc.as_dict())

    async def _door_body(request: Request) -> dict:
        try:
            body = await request.json()
        except Exception:
            return {}
        return body if isinstance(body, dict) else {}

    @app.get("/api/computer/apps")
    async def computer_apps(request: Request):
        """Running apps with an on-screen window — the picker's rows."""
        runner, err = _door_runner()
        if err is not None:
            return err
        _, err = _door_person(request, runner)
        if err is not None:
            return err
        from prometheus.computer.door import DoorRefused

        try:
            return {"apps": await runner.app_names()}
        except DoorRefused as exc:
            return _door_refusal(exc)

    @app.get("/api/sessions/{session_id}/computer")
    async def computer_binding_get(session_id: str):
        runner, err = _door_runner()
        if err is not None:
            return err
        binding = runner.binding_for(session_id)
        return binding.as_dict() if binding is not None else {
            "state": "off", "session_id": session_id}

    @app.put("/api/sessions/{session_id}/computer")
    async def computer_binding_put(session_id: str, request: Request):
        """The toggle: a person picks the app, and the pick is the consent.
        Lasts for the session, at most 8 hours, until DELETE."""
        runner, err = _door_runner()
        if err is not None:
            return err
        by, err = _door_person(request, runner)
        if err is not None:
            return err
        body = await _door_body(request)
        app_name = str(body.get("app") or "").strip()
        if not app_name:
            return JSONResponse(status_code=400, content={"error": "app is required"})
        from prometheus.computer.door import DoorRefused

        try:
            binding = await runner.bind(session_id, app_name, scope="session",
                                        by=by, surface="beacon")
        except DoorRefused as exc:
            return _door_refusal(exc)
        return binding.as_dict()

    @app.delete("/api/sessions/{session_id}/computer")
    async def computer_binding_delete(session_id: str):
        runner, err = _door_runner()
        if err is not None:
            return err
        runner.unbind(session_id)
        runner.stop_session(session_id)
        watches = getattr(runner, "watches", None)
        if watches is not None and callable(getattr(watches, "cancel_session", None)):
            watches.cancel_session(session_id)
        return {"state": "off", "session_id": session_id}

    @app.post("/api/computer/tasks", status_code=202)
    async def computer_task_start(request: Request):
        # Paused (engine/pause.py): no new desktop task starts.
        if (refusal := paused_response(request)) is not None:
            return refusal
        runner, err = _door_runner()
        if err is not None:
            return err
        by, err = _door_person(request, runner)
        if err is not None:
            return err
        body = await _door_body(request)
        session_id = str(body.get("session_id") or "").strip()
        goal = str(body.get("goal") or "").strip()
        if not session_id or not goal:
            return JSONResponse(status_code=400, content={
                "error": "session_id and goal are required"})
        # Device scoping: a desktop task runs inside a chat session, so it is the
        # session's owner who may start one there.
        if not _access.admit(_scope(request), session_id):
            return _unknown_session()
        for key in ("app", "text", "target"):
            if body.get(key) is not None and not isinstance(body.get(key), str):
                return JSONResponse(status_code=400, content={
                    "error": f"{key} must be a string"})
        from prometheus.computer.door import DoorRefused
        from prometheus.computer.task import ComputerTaskInput

        try:
            task = await runner.start(
                ComputerTaskInput(goal=goal, app=body.get("app") or None,
                                  text=body.get("text"),
                                  target=body.get("target") or None),
                session_id=session_id, surface="beacon", by=by)
        except DoorRefused as exc:
            return _door_refusal(exc)
        return JSONResponse(status_code=202, content={
            "task_id": task.task_id, "status": task.status,
            "app": task.app, "session_id": task.session_id})

    @app.get("/api/computer/tasks/{task_id}")
    async def computer_task_get(task_id: str, request: Request):
        runner, err = _door_runner()
        if err is not None:
            return err
        task = runner.get(task_id)
        # The task carries its goal text and session id: a device reads only its own.
        # (STOP below stays open to every valid token on purpose — it can only end a task.)
        if task is None or not _access.owns(_scope(request), task.session_id):
            return JSONResponse(status_code=404, content={"error": "no such task"})
        return task.as_dict()

    @app.post("/api/computer/tasks/{task_id}/stop")
    async def computer_task_stop(task_id: str):
        """Never refused to any authenticated caller: a stop can only end a
        task. No new action starts after it; one in flight may still land."""
        runner, err = _door_runner()
        if err is not None:
            return err
        if runner.get(task_id) is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        return {"task_id": task_id, "stopped": runner.stop(task_id)}

    def _watch_manager(runner: Any):
        mgr = getattr(runner, "watches", None)
        if mgr is None:
            from prometheus.computer.watch import WatchManager

            mgr = WatchManager(runner)
            runner.watches = mgr
        return mgr

    @app.post("/api/computer/watches", status_code=202)
    async def computer_watch_start(request: Request):
        """Start a passive read-only watch on a session's bound window."""
        if (refusal := paused_response(request)) is not None:
            return refusal
        runner, err = _door_runner()
        if err is not None:
            return err
        by, err = _door_person(request, runner)
        if err is not None:
            return err
        body = await _door_body(request)
        session_id = str(body.get("session_id") or "").strip()
        if not session_id:
            return JSONResponse(status_code=400, content={"error": "session_id is required"})
        if not _access.admit(_scope(request), session_id):
            return _unknown_session()
        for key in ("shows", "gone"):
            if body.get(key) is not None and not isinstance(body.get(key), str):
                return JSONResponse(status_code=400, content={"error": f"{key} must be a string"})
        progress = body.get("progress", False)
        if not isinstance(progress, bool):
            return JSONResponse(status_code=400, content={"error": "progress must be a boolean"})
        from prometheus.computer.door import DoorRefused
        from prometheus.computer.watch import DEFAULT_POLL_INTERVAL_S, MAX_DURATION_S, WatchSpec

        poll_s = body.get("poll_interval_s", DEFAULT_POLL_INTERVAL_S)
        dur_s = body.get("max_duration_s", MAX_DURATION_S)
        import math as _math

        if isinstance(poll_s, bool) or not isinstance(poll_s, (int, float)) or not _math.isfinite(float(poll_s)):
            return JSONResponse(status_code=400, content={"error": "poll_interval_s must be a finite number"})
        if isinstance(dur_s, bool) or not isinstance(dur_s, (int, float)) or not _math.isfinite(float(dur_s)):
            return JSONResponse(status_code=400, content={"error": "max_duration_s must be a finite number"})
        try:
            watch = await _watch_manager(runner).start(
                WatchSpec(
                    session_id=session_id,
                    shows=body.get("shows"),
                    gone=body.get("gone"),
                    progress=progress,
                    poll_interval_s=float(poll_s),
                    max_duration_s=float(dur_s),
                ),
                by=by,
            )
        except DoorRefused as exc:
            return _door_refusal(exc)
        return JSONResponse(status_code=202, content=watch.as_dict())

    @app.get("/api/computer/watches")
    async def computer_watch_list(request: Request, session_id: str | None = None):
        runner, err = _door_runner()
        if err is not None:
            return err
        by, err = _door_person(request, runner)
        if err is not None:
            return err
        del by
        scope = _scope(request)
        watches = _watch_manager(runner).list(session_id)
        return {
            "watches": [w.as_dict() for w in watches if _access.owns(scope, w.session_id)],
        }

    @app.delete("/api/computer/watches/{watch_id}")
    async def computer_watch_cancel(watch_id: str):
        """Never refused to any authenticated caller: cancelling only stops observing."""
        runner, err = _door_runner()
        if err is not None:
            return err
        mgr = _watch_manager(runner)
        if mgr.get(watch_id) is None:
            return JSONResponse(status_code=404, content={"error": "no such watch"})
        return {"watch_id": watch_id, "cancelled": mgr.cancel(watch_id)}

    @app.put("/api/devices/{device_id}/computer")
    async def computer_device_mark(device_id: str, request: Request):
        """Mark a device for computer use, or remove a mark.

        Marking is a person's act (W3): a device that is itself marked; the
        first mark comes from Telegram (/computer allow). Removing a mark never
        grants anything, but a device marked a minute ago must not strip the
        owner's: a device removes only its OWN mark, and anyone else's takes
        Telegram (/computer disallow) or the daemon's API token. The token may
        remove a mark and never set one (a model can read it)."""
        from prometheus.permissions import approver as _approver

        runner, err = _door_runner()
        if err is not None:
            return err
        body = await _door_body(request)
        on = body.get("computer") is True
        by = _approver.from_request(request)
        if on or by.kind != _approver.GLOBAL_TOKEN:
            by, err = _door_person(request, runner)
            if err is not None:
                return err
            if not on and not (by.kind == _approver.DEVICE and by.id == device_id):
                return JSONResponse(status_code=403, content={
                    "error": "only_own_mark",
                    "detail": ("A device may remove only its own computer-use mark. Removing another device's "
                               "mark takes Telegram (/computer disallow <device id>) or the API token.")})
        try:
            marked = _devices_or_create().set_computer(device_id, on, by=by.label)
        except ValueError as exc:  # a held device is never marked
            return JSONResponse(status_code=409, content={"error": "held_device", "detail": str(exc)})
        if not marked:
            return JSONResponse(status_code=404, content={"error": "no live device"})
        return {"id": device_id, "computer": on}

    @app.put("/api/devices/{device_id}/origin")
    async def device_origin_mark(device_id: str, request: Request):
        """Mark a scoped device's voice origin, or clear the mark. OPERATOR ONLY.

        The mark declares what a node IS (a voice box, a carried PTT device); the daemon derives the turn's
        capability set from it (permissions/origins.py). It is the operator's explicit grant — a device can
        never set or change its own origin, and the global token may (an operator at the machine). The body's
        ``origin`` is one of the policy's names, or null to clear; an unknown name is refused, never guessed.
        """
        identity = getattr(request.state, "device_identity", None)
        if identity is None or not identity.is_operator:
            return JSONResponse(status_code=403, content={"error": "operator_only"})
        try:
            body = await request.json()
        except Exception:
            return JSONResponse(status_code=400, content={"error": "invalid JSON body"})
        if not isinstance(body, dict) or "origin" not in body:
            return JSONResponse(status_code=400, content={"error": 'send {"origin": "<name>"} or {"origin": null}'})
        from prometheus.permissions.origins import _CAPABILITY_SETS

        origin = body["origin"]
        if origin is not None and origin not in _CAPABILITY_SETS:
            return JSONResponse(status_code=400, content={
                "error": "unknown_origin",
                "detail": f"origin is one of {', '.join(sorted(_CAPABILITY_SETS))}, or null to clear"})
        from prometheus.permissions import approver as _approver

        by = _approver.from_request(request)
        marked = _devices_or_create().set_origin(device_id, origin, by=by.label)
        if not marked:
            return JSONResponse(status_code=404, content={"error": "no live device"})
        return {"id": device_id, "origin": origin}

    # The catalog is a list of DEFAULTS, not the set of models this daemon can
    # run. The model string in prometheus.yaml is free-form — only the PROVIDER
    # name is validated — so anything a provider ships is reachable today by
    # editing config, with no Prometheus release. A client that renders this
    # catalog as a closed menu tells the user the opposite, and the only place
    # that said otherwise was a Python docstring.
    #
    # This travels in the response rather than living in the client because the
    # daemon is the thing that knows: the list is configured, not discovered,
    # precisely because discovery is not uniformly possible (xAI 403s on
    # GET /v1/models for standard SuperGrok subscribers; Z.ai and Alibaba
    # document no models endpoint on their OpenAI-compatible surfaces).
    #
    # Additive: a client that ignores `catalog_note` is exactly as correct as
    # it was before.
    _CATALOG_NOTE = {
        "defaults_not_limits": True,
        "summary": (
            "These are defaults, not limits. Model names are free-form — add a "
            "newer version under any provider or from the chat model picker "
            "(no restart or Prometheus update needed)."
        ),
        "run_any_model": "slash_commands.<key>.model",
        "extend_this_list": "slash_commands.<key>.models",
        "why_not_fetched": (
            "The list is configured rather than fetched because model discovery "
            "is not uniformly available: xAI returns 403 on GET /v1/models for "
            "standard SuperGrok subscribers, and Z.ai and Alibaba document no "
            "models endpoint on their OpenAI-compatible surfaces."
        ),
        "config_file": "prometheus.yaml",
    }

    @app.get("/api/models")
    async def list_models():
        if getattr(app.state, "model_router", None) is None:
            return JSONResponse(status_code=503, content={"error": "model router unavailable"})
        # The Local row reports the primary's reachability: ask it again first when the last answer is past the TTL
        # (bounded by the probe timeout; concurrent requests share one probe).
        reg = _registry()
        if reg is not None and reg.get(_LOCAL_MODEL_KEY) is not None and reg.is_stale(_LOCAL_MODEL_KEY):
            await reg.probe(_LOCAL_MODEL_KEY)
        return {
            "models": _model_catalog(),
            "default_key": _LOCAL_MODEL_KEY,
            "catalog_note": _CATALOG_NOTE,
        }

    # ── A model name the owner adds to a cloud preset's picker list (web/model_choices.py) ──
    # Operator only (route_access.OPERATOR_ONLY, and the handler says so too): a session still picks only from the
    # list, and only the owner can lengthen it. Saved to slash_commands.<preset>.models AND the running config, so
    # the answer's key is choosable at once and after a restart.

    def _choice_answer(preset: str, model: str) -> dict:
        # `models` is GET /api/models' `models`, built after the change: the picker redraws from this answer.
        return {"key": f"{preset}{_MODEL_SEP}{model}", "models": _model_catalog()}

    async def _choice_body(request: Request) -> Any:
        try:
            return await request.json()
        except ValueError:
            return None

    @app.post("/api/models/{preset}/choices")
    async def add_model_choice(preset: str, request: Request):
        from prometheus.web import model_choices as mc
        from prometheus.web.pairing_routes import operator_refusal

        if (refusal := operator_refusal(request, bool(_api_token))) is not None:
            return refusal
        body = await _choice_body(request)
        # From here to the write nothing awaits, so two adds cannot interleave their read and write of the file.
        try:
            model = mc.model_from_body(body)
            models = mc.list_with(preset, model, config)
            if models is not None:
                mc.save_list(getattr(app.state, "config_path", None), preset, models)
                mc.apply_running(config, preset, models)
                logger.info("models: %s added to the %s picker list (saved to slash_commands.%s.models)",
                            model, preset, preset)
        except mc.ChoiceRefusal as refused:
            return JSONResponse(status_code=refused.status, content=refused.as_json())
        return _choice_answer(preset, model)

    @app.delete("/api/models/{preset}/choices/{model:path}")
    async def remove_model_choice(preset: str, model: str, request: Request):
        from prometheus.web import model_choices as mc
        from prometheus.web.pairing_routes import operator_refusal

        if (refusal := operator_refusal(request, bool(_api_token))) is not None:
            return refusal
        try:
            name = mc.clean_model(model)
            models = mc.list_without(preset, name, config)
            mc.save_list(getattr(app.state, "config_path", None), preset, models)
            mc.apply_running(config, preset, models)
            logger.info("models: %s taken off the %s picker list (saved to slash_commands.%s.models)",
                        name, preset, preset)
        except mc.ChoiceRefusal as refused:
            return JSONResponse(status_code=refused.status, content=refused.as_json())
        return _choice_answer(preset, name)

    # ── Worker model (Beacon Settings → Worker model) ────────────────
    # The one operator choice for spawned workers (tasks/worker_settings.py).
    # null = Same as chat: a worker runs on its conversation's route. A key is
    # a picker key from the catalog above, validated here and stored by the
    # setting itself (never in prometheus.yaml); its credential is checked at
    # spawn, where a missing one is refused with that reason.

    def _worker_model_view() -> dict:
        from prometheus.tasks.worker_settings import get_worker_model_setting

        setting = get_worker_model_setting()
        key = setting.current()
        return {
            "model": key,
            "same_as_chat": key is None,
            "source": setting.source,
            "choices": [
                {"key": row.get("key"), "label": row.get("label"),
                 "provider": row.get("provider"), "model": row.get("model")}
                for row in _model_catalog()
            ],
        }

    @app.get("/api/workers/model")
    async def get_worker_model():
        return _worker_model_view()

    @app.put("/api/workers/model")
    async def set_worker_model(body: dict):
        from prometheus.tasks.worker_settings import get_worker_model_setting

        raw = body.get("model")
        key = str(raw).strip() if raw else None
        try:
            get_worker_model_setting().set(key)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return _worker_model_view()

    # ── A spawned worker asks its parent conversation for approval (PR-6) ──
    # A public route (web/public_routes.py): a worker has no API token, it has
    # a per-worker token the task manager minted and holds in memory. The
    # request is filed in the approval queue under the worker's PARENT
    # conversation, approve-once, and this waits for a PERSON's answer.
    # Nothing here approves anything: no queue, a wrong token, a stopped
    # worker or a remote peer is a refusal.
    from prometheus.tasks.worker_auth import RateLimiter as _WorkerRateLimiter

    _worker_rate = _WorkerRateLimiter()

    _withdrawing_for: weakref.WeakSet = weakref.WeakSet()

    def _withdraw_when_workers_end(manager: Any) -> None:
        """Have *manager* tell this app the moment a worker's process ends, so its approval requests are withdrawn
        (``ApprovalQueue.withdraw_worker``): a request nothing can act on must not wait on anyone's screen. Wired on
        a worker's first request, once per manager, and reads the queue at the time of the end."""
        if manager in _withdrawing_for:
            return

        async def withdraw(task_id: str, why: str) -> None:
            queue = app.state.approval_queue
            if queue is not None and hasattr(queue, "withdraw_worker"):
                await queue.withdraw_worker(task_id, why=why)

        manager.add_process_end_listener(withdraw)
        _withdrawing_for.add(manager)

    @app.post("/api/workers/approvals")
    async def worker_approval(request: Request):
        # In this order, so nothing about the caller is trusted before it is
        # checked and no body is read for a caller that fails a check:
        # same machine -> the worker's token (HEADERS) -> its pending cap and
        # rate limit -> a capped body (chunked or not) -> cleaned card text.
        import json as _wjson

        from prometheus.tasks import worker_auth as wa
        from prometheus.tasks.manager import get_task_manager

        if not (is_same_machine(request) and is_loopback_host_header(request.headers.get("host"))):
            return JSONResponse(status_code=403, content={
                "error": "not_loopback",
                "detail": "a worker's approval request is only accepted from this machine"})
        manager = get_task_manager()
        task = manager.verify_worker_token(
            request.headers.get(wa.HEADER_TASK, ""), request.headers.get(wa.HEADER_TOKEN, ""))
        if task is None:
            return JSONResponse(status_code=401, content={
                "error": "unknown_worker",
                "detail": "no running worker holds that token"})
        _withdraw_when_workers_end(manager)
        queue = app.state.approval_queue
        from prometheus.permissions.approval_queue import worker_queue as _worker_queue

        primary = _worker_queue(queue)
        if primary is None or not hasattr(primary, "request_approval"):
            return {"result": "denied",
                    "reason": "no approval queue: nobody can approve a worker's request"}
        # A worker's limit is WORKING time (workers.timeout_minutes): while its request waits for a person, the queue
        # stops the worker's clock with the task manager's (ApprovalQueue.worker_clock). Bound once per queue.
        _clock = getattr(get_task_manager(), "waiting_for_approval", None)
        if _clock is not None and getattr(primary, "worker_clock", None) is None:
            primary.worker_clock = _clock
        open_now = sum(1 for a in primary.list_pending()
                       if getattr(a, "worker_task_id", None) == task.id)
        if open_now >= wa.MAX_PENDING_PER_WORKER:
            return JSONResponse(status_code=429, content={
                "result": "denied",
                "reason": f"this worker already has {open_now} requests waiting for a person"})
        if not _worker_rate.allow(task.id):
            return JSONResponse(status_code=429, content={
                "result": "denied", "reason": "too many approval requests from this worker"})
        raw = bytearray()
        async for chunk in request.stream():
            raw.extend(chunk)
            if len(raw) > wa.MAX_BODY_BYTES:
                return JSONResponse(status_code=413, content={
                    "result": "denied", "reason": "approval request body too large"})
        try:
            body = _wjson.loads(bytes(raw) or b"{}")
        except ValueError:
            return JSONResponse(status_code=400, content={
                "result": "denied", "reason": "approval request body is not JSON"})
        if not isinstance(body, dict):
            return JSONResponse(status_code=400, content={
                "result": "denied", "reason": "approval request body is not an object"})
        session = task.session_id or ""
        chat_id = None
        if session.startswith("telegram:") and session.split(":", 1)[1].lstrip("-").isdigit():
            chat_id = int(session.split(":", 1)[1])
        # The model's words, on a card a person reads: one line each, capped,
        # no control characters (worker_auth.clean_card_text).
        tool_name = wa.clean_card_text(body.get("tool_name") or "?", wa.TOOL_NAME_CHARS)
        reason = wa.clean_card_text(body.get("reason") or tool_name, wa.REASON_CHARS)
        what = wa.clean_card_text(task.description, wa.DESCRIPTION_CHARS)
        arguments = body.get("arguments") if isinstance(body.get("arguments"), dict) else None
        # The body was read (awaited) since the token was checked, and the worker may have ended meanwhile, after
        # its end was announced: a request filed now would wait on screen for nobody. So check again, and file it
        # with no await in between (request_approval registers before its first await), so any end from here on
        # reaches the listener above and withdraws it.
        if manager.verify_worker_token(
                request.headers.get(wa.HEADER_TASK, ""), request.headers.get(wa.HEADER_TOKEN, "")) is None:
            return JSONResponse(status_code=401, content={
                "error": "unknown_worker", "detail": "the worker ended while it was asking"})
        result = await primary.request_approval(
            tool_name,
            f"Worker {task.id} ({what}) asks: {reason}",
            chat_id=chat_id,
            arguments=arguments,
            once_only=True,
            worker_task_id=task.id,
            session_id=task.session_id,
        )
        return {"result": getattr(result, "value", str(result))}

    @app.get("/api/sessions/{session_id}/model")
    async def get_session_model(session_id: str):
        router = getattr(app.state, "model_router", None)
        if router is None:
            return JSONResponse(status_code=503, content={"error": "model router unavailable"})
        return _effective_model(router, session_id)

    @app.post("/api/sessions/{session_id}/model")
    async def set_session_model(session_id: str, body: dict):
        router = getattr(app.state, "model_router", None)
        if router is None:
            return JSONResponse(status_code=503, content={"error": "model router unavailable"})
        if session_id in _RESERVED_SESSIONS:
            return JSONResponse(status_code=400, content={
                "error": f"session_id {session_id!r} is reserved and cannot hold a model override"})
        key = str(body.get("key", "")).strip()
        if not key:
            return JSONResponse(status_code=400, content={"error": "key is required"})
        if key == _LOCAL_MODEL_KEY:
            router.clear_override(session_id)
            return _effective_model(router, session_id)
        # The same switch the chat commands honour (cmd_provider_override,
        # cmd_backend_override): off means no NEW choice from any surface. Going
        # back to the default (above, and DELETE) is never refused.
        if not getattr(router.config, "overrides_enabled", True):
            return JSONResponse(status_code=403, content={
                "error": "model overrides are disabled (router.overrides.enabled: false "
                         "in prometheus.yaml); this session stays on the default model"})
        # Composite-aware: "qwen" takes the preset default, "qwen:qwen3.7-plus"
        # takes that model — but only if it is in the preset's vetted list, so a
        # client still cannot name an arbitrary model (let alone a provider).
        preset = _resolve_model_target(key, config)
        if preset is None:
            return JSONResponse(status_code=400, content={
                "error": f"unknown model key {key!r}; choose a key from GET /api/models"})
        if preset.get("backend"):
            # Probe BEFORE switching: the first turn then has a fresh window and
            # the box's detected vision, or the switch fails now with the probe's
            # reason instead of a turn failing later against a stale budget.
            reg = _registry()
            if reg is not None:
                st = await reg.probe(preset["backend"], force=True)
                if not st.ok:
                    return JSONResponse(status_code=503, content={
                        "error": f"backend {preset['backend']!r} is down: {st.error}",
                        "backend": preset["backend"], "health": _backend_health(preset["backend"])})
                preset = dict(preset)
                if not preset.get("model") and st.model:
                    preset["model"] = st.model
                if st.vision is True:
                    preset["vision"] = True
        try:
            # The picker key is what gets stored, so a restart resolves the
            # same choice again (WP-X.7).
            router.set_override(session_id, preset, key=key)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        return _effective_model(router, session_id)

    @app.delete("/api/sessions/{session_id}/model")
    async def clear_session_model(session_id: str):
        router = getattr(app.state, "model_router", None)
        if router is None:
            return JSONResponse(status_code=503, content={"error": "model router unavailable"})
        router.clear_override(session_id)  # idempotent — silent no-op if none set / reserved
        return _effective_model(router, session_id)

    # ── Provider API keys (MODELS KEYS UI sprint) — booleans out, secrets in ──
    #
    # GET returns the service catalog with set/not-set BOOLEANS only — never a
    # value, prefix, or length. PUT persists each key to the daemon env file
    # (config/env_file.set_env_value — 0600, dedup) AND exports it into
    # os.environ, so the key is live IMMEDIATELY in this same process:
    #   - ProviderRegistry.create reads config["api_key_env"] from os.environ
    #     at provider-CREATE time (providers/registry.py),
    #   - cmd_provider_override checks os.environ at command time
    #     (gateway/commands.py), and
    #   - _model_catalog above checks os.environ at request time,
    # so GET /api/models flips `available` without a daemon restart.
    #
    # Clearing: an empty-string value is an explicit clear — we keep a
    # deliberate blank `VAR=` assignment in the env file (the same convention
    # config/api_token.py reads as "deliberately blank", and load_env_file's
    # setdefault keeps harmless on next boot) and pop the var from os.environ.
    #
    # NEVER log values. Log lines carry the service id + env-var NAME only.
    from prometheus.providers.key_catalog import provider_key_services

    _KEY_VALUE_MAX_CHARS = 4096  # sanity cap; real provider keys are far shorter

    from prometheus.providers import plans as _plans

    def _plan_fields(service_id: str) -> dict:
        # Subscription plans (providers/plans.py), in the shape the apps record against
        # (docs/reference/subscription-plans.md). No host anywhere: a client picks a plan by id, and the plan in use
        # is an id too ("workspace" for a workspace host, "custom" for a hand-set endpoint on no list).
        plans = _plans.plans_for(service_id)
        endpoint_env = _plans.endpoint_env_for(service_id)
        return {
            "plans": [
                {
                    "id": p.id,
                    "label": p.label,
                    "subscription": p.terms == _plans.TERMS_INTERACTIVE,
                    # The terms label: the one-line note for a plan its provider limits to interactive use, else null.
                    "terms": p.terms_note if p.terms == _plans.TERMS_INTERACTIVE else None,
                    "default": i == 0,
                    # True for the plan that takes input of its own (a workspace id and region).
                    "custom": p.id == _plans.WORKSPACE_PLAN,
                    # The region slugs a custom (workspace) plan accepts; empty for every other plan.
                    "regions": list(_plans.WORKSPACE_REGIONS) if p.id == _plans.WORKSPACE_PLAN else [],
                    "separate_keys": p.separate_keys,
                    "models": list(p.models),
                }
                for i, p in enumerate(plans)
            ],
            "plan": _plans.active_plan(service_id, config),
            "endpoint_set": bool(endpoint_env and os.environ.get(endpoint_env)),
            "plan_pinned_in_config": bool(plans) and _plans.base_url_pinned_in_config(service_id, config),
        }

    def _provider_keys_payload() -> dict:
        warnings = _plans.unattended_warnings(config)
        return {
            "capabilities": {"plans": 1},
            "workspace_regions": list(_plans.WORKSPACE_REGIONS),
            "services": [
                {
                    "id": svc.id,
                    "label": svc.label,
                    "kind": svc.kind,
                    "env_vars": [
                        {"name": name, "set": bool(os.environ.get(name))}
                        for name in svc.env_vars
                    ],
                    "docs_url": svc.docs_url,
                    "default_model": svc.default_model,
                    **_plan_fields(svc.id),
                    "warnings": warnings.get(svc.id, []),
                }
                for svc in provider_key_services(config)
            ]
        }

    @app.get("/api/providers/keys")
    async def get_provider_keys():
        return _provider_keys_payload()

    @app.put("/api/providers/keys/{service_id}")
    async def put_provider_keys(service_id: str, body: dict):
        import logging as _logging

        from prometheus.config.env_file import set_env_values

        svc = next(
            (s for s in provider_key_services(config) if s.id == service_id),
            None,
        )
        if svc is None:
            return JSONResponse(status_code=404, content={
                "error": f"unknown service {service_id!r}; "
                         "choose an id from GET /api/providers/keys"})
        values = body.get("values")
        if not isinstance(values, dict) or not values:
            return JSONResponse(status_code=400, content={
                "error": 'body must be {"values": {ENV_VAR: "key", ...}}'})

        # Validate EVERYTHING before writing anything — a bad var name means
        # no partial persist. Names must belong to this service (that is the
        # whole allowlist: nothing outside the catalog is ever written).
        cleaned: dict[str, str] = {}
        for name, value in values.items():
            if name not in svc.env_vars:
                return JSONResponse(status_code=400, content={
                    "error": f"env var {name!r} does not belong to service "
                             f"{service_id!r} (expected: {', '.join(svc.env_vars)})"})
            if not isinstance(value, str):
                return JSONResponse(status_code=400, content={
                    "error": f"value for {name} must be a string"})
            value = value.strip()  # pasted keys arrive with stray whitespace
            if len(value) > _KEY_VALUE_MAX_CHARS:
                return JSONResponse(status_code=400, content={
                    "error": f"value for {name} is implausibly long"})
            from prometheus.config.env_file import env_value_problem

            if problem := env_value_problem(value):
                # The env file is line-based — a control character (esp. \n)
                # in a value could inject a second VAR= assignment.
                return JSONResponse(status_code=400, content={
                    "error": f"value for {name} {problem}"})
            cleaned[name] = value

        # A plan, when one is sent, is saved TOGETHER with the key: a plan's host takes only that plan's key, so
        # moving an old key to a new host is never what a person meant. The endpoint is written only from the
        # fixed list in providers/plans.py (or the one workspace pattern), never from the body.
        endpoint_write: tuple[str, str] | None = None
        if "plan" in body or "workspace" in body:
            plan_id = body.get("plan")
            plan = _plans.plan_by_id(service_id, plan_id) if isinstance(plan_id, str) else None
            if not _plans.plans_for(service_id):
                return JSONResponse(status_code=400, content={
                    "error": f"service {service_id!r} has no plans"})
            if plan is None:
                return JSONResponse(status_code=400, content={
                    "error": "plan must be one of: "
                             + ", ".join(p.id for p in _plans.plans_for(service_id))})
            if _plans.active_plan(service_id, config) is None:
                # prometheus.yaml points this service at another provider, which never reads the plan's variable.
                return JSONResponse(status_code=409, content={
                    "error": f"prometheus.yaml sets slash_commands.{service_id}.provider, so a plan would not "
                             "apply; remove it to choose a plan here"})
            key_var = svc.env_vars[0]
            if not cleaned.get(key_var):
                return JSONResponse(status_code=400, content={
                    "error": f"a plan is saved together with its key: send {key_var} in values"})
            # An endpoint set by hand (on no list) is the owner's own; replacing it is said out loud.
            if _plans.active_plan(service_id, config) == _plans.CUSTOM_PLAN and body.get("replace_custom") is not True \
                    and not _plans.base_url_pinned_in_config(service_id, config):
                return JSONResponse(status_code=409, content={
                    "error": "this provider uses an endpoint set by hand; send \"replace_custom\": true to "
                             "replace it with a plan"})
            if _plans.base_url_pinned_in_config(service_id, config):
                return JSONResponse(status_code=409, content={
                    "error": f"prometheus.yaml sets slash_commands.{service_id}.base_url, which wins over a "
                             "saved plan; remove it to choose a plan here"})
            if plan.id == _plans.WORKSPACE_PLAN:
                ws = body.get("workspace")
                if not isinstance(ws, dict):
                    return JSONResponse(status_code=400, content={
                        "error": 'the workspace plan needs "workspace": {"id": ..., "region": ...}'})
                try:
                    endpoint = _plans.workspace_endpoint(ws.get("id"), ws.get("region"))
                except _plans.PlanError as exc:
                    return JSONResponse(status_code=400, content={"error": str(exc)})
            elif body.get("workspace") is not None:
                return JSONResponse(status_code=400, content={
                    "error": "workspace is only for the workspace plan"})
            else:
                # The default plan clears the variable, so the provider's own default applies.
                endpoint = "" if plan is _plans.plans_for(service_id)[0] else plan.endpoint
            endpoint_write = (_plans.endpoint_env_for(service_id), endpoint)

        # One rewrite of the env file for the key and its endpoint together, then the live environment: a failed
        # write changes neither, so a key is never left paired with the wrong host.
        file_writes = dict(cleaned)
        if endpoint_write is not None:
            file_writes[endpoint_write[0]] = endpoint_write[1]
        set_env_values(file_writes)  # a blank value is a deliberate blank line, api_token-style
        for name, value in file_writes.items():
            if value:
                os.environ[name] = value
            else:
                os.environ.pop(name, None)
        for name, value in cleaned.items():
            _logging.getLogger(__name__).info(
                "provider key %s: %s %s",
                service_id, "set" if value else "cleared", name,
            )
        if endpoint_write is not None:
            # The plan id, never the endpoint: a workspace host names the account.
            _logging.getLogger(__name__).info(
                "provider plan %s: %s (%s)", service_id, body.get("plan"), endpoint_write[0])

        # Sessions already on this provider rebuild against what was just saved on their next turn: no restart.
        router = getattr(app.state, "model_router", None)
        if router is not None and svc.kind == "llm":
            router.refresh_preset(service_id, config)

        # Same booleans as GET so the client refreshes its view from us.
        return _provider_keys_payload()

    # --- xAI SuperGrok OAuth (device-code) — remote login surface ----------
    # Lets Beacon sign the daemon in with a SuperGrok subscription instead of a
    # metered XAI_API_KEY. The provider resolver (registry._resolve_xai_credential)
    # prefers a stored OAuth token over the key, so a successful login here takes
    # effect on the next xai request with no restart. Device-code = no loopback,
    # so it works from a remote Beacon against the mini.
    #
    # `login` returns the verification URL + user code IMMEDIATELY and polls in a
    # background task; the client polls GET to watch `pending` flip to logged_in.
    _xai_login: dict = {"pending": False, "verification_uri": None,
                        "user_code": None, "error": None}

    @app.get("/api/providers/xai/oauth")
    async def xai_oauth_status():
        from prometheus.providers import xai_oauth
        status = xai_oauth.token_status()
        return {**status, "pending": _xai_login["pending"],
                "verification_uri": _xai_login["verification_uri"],
                "user_code": _xai_login["user_code"],
                "last_error": _xai_login["error"]}

    @app.post("/api/providers/xai/oauth/login")
    async def xai_oauth_login():
        import asyncio

        from prometheus.providers import xai_oauth

        if _xai_login["pending"]:
            # Idempotent: a login is already in flight — hand back its code.
            return {"pending": True,
                    "verification_uri": _xai_login["verification_uri"],
                    "user_code": _xai_login["user_code"]}
        try:
            begin = await asyncio.to_thread(xai_oauth.begin_device_login)
        except Exception as exc:
            return JSONResponse(status_code=502, content={
                "error": f"could not start xAI device login: {exc}"})

        _xai_login.update(pending=True, error=None,
                          verification_uri=begin["verification_uri"],
                          user_code=begin["user_code"])

        async def _finish():
            try:
                await asyncio.to_thread(xai_oauth.complete_device_login, begin)
            except Exception as exc:  # denial / timeout — surfaced via status
                _xai_login["error"] = str(exc)
            finally:
                _xai_login["pending"] = False
                _xai_login["verification_uri"] = None
                _xai_login["user_code"] = None

        asyncio.create_task(_finish())
        return {"pending": True, "verification_uri": begin["verification_uri"],
                "user_code": begin["user_code"], "expires_in": begin["expires_in"]}

    @app.delete("/api/providers/xai/oauth")
    async def xai_oauth_logout():
        from prometheus.providers import xai_oauth
        return {"logged_out": xai_oauth.logout()}

    @app.post("/api/code")
    async def create_coding_run(body: dict, request: Request):
        # Paused (engine/pause.py): no new coding run starts.
        if (refusal := paused_response(request)) is not None:
            return refusal
        from uuid import uuid4 as _uuid4

        from prometheus.coding.managed import create_coding_managed_task
        from prometheus.tasks.manager import get_task_manager

        # The master switch, checked BEFORE anything is validated or spawned.
        # This route is the reason coding.enabled matters more than a local
        # CLI flag: it launches model-authored command execution over the
        # network. The key shipped defaulting to false and gated nothing, so
        # "coding is off" was true in the config and false in the daemon.
        if not (config.get("coding", {}) or {}).get("enabled", False):
            return JSONResponse(status_code=403, content={
                "error": "coding mode is disabled",
                "detail": "Set coding.enabled: true in prometheus.yaml and "
                          "restart the daemon to allow coding runs.",
            })

        repo = str(body.get("repo", "")).strip()
        description = str(body.get("description", "")).strip()
        acceptance = str(body.get("acceptance_command", "")).strip()
        if not (repo and description and acceptance):
            return JSONResponse(status_code=400, content={
                "error": "repo, description and acceptance_command are required"
            })
        try:
            repo_path = _resolve_coding_repo(repo)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})

        coding_task_id = str(body.get("task_id") or f"c{_uuid4().hex[:8]}")
        try:
            record = await create_coding_managed_task(
                get_task_manager(),
                repo=str(repo_path),
                description=description,
                acceptance_command=acceptance,
                task_id=coding_task_id,
                cwd=str(Path.home()),
                max_rounds=int(body.get("max_rounds", 30)),
                max_wall_seconds=int(body.get("max_wall_seconds", 1200)),
            )
        except Exception as exc:
            return JSONResponse(status_code=500, content={"error": str(exc)})
        if record.status in ("blocked", "failed"):
            # SecurityGate refused the command at registration ("blocked"), or the
            # launch did not take ("failed"). Either way no run exists to stream,
            # so this must not return a task_id the client will poll forever.
            return JSONResponse(status_code=400, content={
                "error": record.error or "task rejected at registration"
            })
        # Begin live-streaming this run's rounds over the WS (read-only tail).
        # The session_id matches both the coding telemetry key and the managed
        # task's session_id, so the run's terminal event stops this tail.
        stream = getattr(app.state, "coding_stream", None)
        if stream is not None:
            stream.start_tail(f"coding:{coding_task_id}")
        return {
            "task_id": record.id,            # managed-task handle (poll this)
            "coding_task_id": coding_task_id,  # names the branch coding/<id>
            "status": record.status,
            "output_file": str(record.output_file),
        }

    # ── Loop Manager project files — read/write TASKS.md/LOOP.md/PROGRESS.md at a git repo's
    # root (Option B: remote Beacon edits files on the daemon host). NARROW + specific errors.
    @app.get("/api/project-file")
    async def read_project_file(repo: str = "", name: str = ""):
        """Read a project file. 400 (specific) on a bad request; 404 when the file is absent."""
        try:
            target = _resolve_project_file(repo, name)
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        if not target.exists():
            return JSONResponse(status_code=404, content={"error": f"file not found: {name}"})
        try:
            content = target.read_text(encoding="utf-8")
            mtime_ms = target.stat().st_mtime * 1000.0
        except OSError as exc:
            return JSONResponse(status_code=500, content={"error": f"read failed: {exc}"})
        return {"content": content, "mtimeMs": mtime_ms}

    @app.put("/api/project-file")
    async def write_project_file(body: dict):
        """Write a project file — ONLY {TASKS.md, LOOP.md, PROGRESS.md}, ONLY at the top level of
        an existing git repo (the SAME repo/.git validation /api/code uses). Every rejection
        returns its specific reason; this never touches /api/files' sandbox."""
        content = body.get("content", "")
        if not isinstance(content, str):
            return JSONResponse(status_code=400, content={"error": "content must be a string"})
        try:
            target = _resolve_project_file(str(body.get("repo", "")), str(body.get("name", "")))
        except ValueError as exc:
            return JSONResponse(status_code=400, content={"error": str(exc)})
        try:
            target.write_text(content, encoding="utf-8")
            mtime_ms = target.stat().st_mtime * 1000.0
        except OSError as exc:
            return JSONResponse(status_code=500, content={"error": f"write failed: {exc}"})
        return {"mtimeMs": mtime_ms}

    @app.get("/api/code/{task_id}")
    async def get_coding_run(task_id: str):
        from prometheus.coding.session import parse_coding_report
        from prometheus.tasks.manager import get_task_manager

        record = get_task_manager().get_task(task_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        output = ""
        try:
            output = record.output_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            pass
        # The report is parsed server-side from the FULL output and returned as its own field
        # (Beacon#130 / audit P9.10). It used to be recoverable only from output_tail, but the
        # tail slices the file's last 4000 bytes while the report is its LAST JSON OBJECT — so any
        # report larger than the cap began mid-object and no client could parse it. That is
        # reachable: acceptance_output_tail is capped at 3000 and diff_stat is uncapped, so a run
        # touching many files overflows. A finished run then rendered as "No report".
        report = parse_coding_report(output)
        # output_tail stays, and stays a TAIL: it is the diagnostic end of the log (tracebacks,
        # the last tool output), not a transport for structured data. Nothing that read it before
        # loses anything — this is purely additive.
        return {
            "task_id": record.id,
            "status": record.status,
            "description": record.description,
            "created_at": record.created_at,
            "started_at": record.started_at,
            "ended_at": record.ended_at,
            "return_code": record.return_code,
            "error": record.error,
            "report": report,
            "output_tail": output[-4_000:],
        }

    @app.post("/api/code/{task_id}/stop")
    async def stop_coding_run(task_id: str):
        """Cancel a running coding task — SIGTERM→SIGKILL the subprocess. Thin
        wrapper over BackgroundTaskManager.stop_task (which already marks the
        task ``killed``, persists, and emits completion)."""
        from prometheus.tasks.manager import get_task_manager

        mgr = get_task_manager()
        if mgr.get_task(task_id) is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        try:
            record = await mgr.stop_task(task_id)
        except ValueError:
            # Already terminal / not a running task.
            return JSONResponse(status_code=409, content={"error": "task is not running"})
        except Exception as exc:  # noqa: BLE001 — surface, never 500-with-traceback
            return JSONResponse(status_code=500, content={"error": str(exc)})
        return {"task_id": record.id, "status": record.status}

    # ── Mid-run supervision (Loop Manager Sprint 2) — pause / inject / resume ──
    # Thin writers of the run's control file (coding/control.py); the coding
    # subprocess polls it at its episode seam. Run-id resolution mirrors /stop
    # (managed task_id → 404 if unknown); the control file is keyed by the coding
    # id (the task's session_id, ``coding:<id>``). No shell command is executed
    # here, so there is nothing to SecurityGate — the bearer auth on /api/ is the
    # access boundary, and the injected steer is TRUSTED human guidance
    # (provenance=supervisor), not an executable. Idempotent + non-destructive on
    # already-in-state; 409 once the run is terminal (a finished run can't steer).

    def _control_path_for(record) -> "Path":
        from prometheus.coding.control import control_path
        from prometheus.coding.managed import coding_control_dir
        coding_id = (record.session_id or "").removeprefix("coding:") or record.id
        return control_path(coding_control_dir(coding_id))

    @app.post("/api/code/{task_id}/pause")
    async def pause_coding_run(task_id: str):
        from prometheus.coding.control import read_state_for_write, with_paused, write_state
        from prometheus.tasks.manager import get_task_manager
        from prometheus.tasks.types import TERMINAL_STATUSES

        record = get_task_manager().get_task(task_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        if record.status in TERMINAL_STATUSES:
            return JSONResponse(status_code=409, content={"error": "run is not active"})
        path = _control_path_for(record)
        state = read_state_for_write(path)
        if state.paused:
            return {"task_id": task_id, "status": "already-paused"}
        write_state(path, with_paused(state, True))
        return {"task_id": task_id, "status": "paused"}

    @app.post("/api/code/{task_id}/resume")
    async def resume_coding_run(task_id: str):
        from prometheus.coding.control import read_state_for_write, with_paused, write_state
        from prometheus.tasks.manager import get_task_manager
        from prometheus.tasks.types import TERMINAL_STATUSES

        record = get_task_manager().get_task(task_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        if record.status in TERMINAL_STATUSES:
            return JSONResponse(status_code=409, content={"error": "run is not active"})
        path = _control_path_for(record)
        state = read_state_for_write(path)
        if not state.paused:
            return {"task_id": task_id, "status": "not-paused"}
        write_state(path, with_paused(state, False))
        return {"task_id": task_id, "status": "resumed"}

    @app.post("/api/code/{task_id}/inject")
    async def inject_coding_run(task_id: str, body: dict):
        """Body: ``{ "text": <the correction> }``. Queues a human steer the run applies at its
        next episode seam, trust-tagged ``provenance="supervisor"``."""
        from uuid import uuid4 as _uuid4

        from prometheus.coding.control import Injection, read_state_for_write, with_injection, write_state
        from prometheus.tasks.manager import get_task_manager
        from prometheus.tasks.types import TERMINAL_STATUSES

        text = str(body.get("text", "")).strip()
        if not text:
            return JSONResponse(status_code=400, content={"error": "text (the correction) is required"})
        if len(text) > 8000:
            return JSONResponse(status_code=400, content={"error": "correction too long (max 8000 chars)"})
        record = get_task_manager().get_task(task_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        if record.status in TERMINAL_STATUSES:
            return JSONResponse(status_code=409, content={"error": "run is not active — cannot steer a finished run"})
        path = _control_path_for(record)
        injection = Injection(id=_uuid4().hex[:8], text=text)
        write_state(path, with_injection(read_state_for_write(path), injection))
        return {"task_id": task_id, "status": "injected", "injection_id": injection.id}

    @app.get("/api/code/{task_id}/diff")
    async def get_coding_diff(task_id: str):
        """Full unified diff of a finished coding run's artifact commit.

        Reads ``sandbox_root`` from the run's report (the daemon's own trusted
        output), validates it resolves UNDER ~/.prometheus/coding and is a git
        repo (defense in depth), and runs ``git -C <root> diff HEAD~1..HEAD`` —
        the same range that produced the report's ``diff_stat``. ``ready:false``
        while the run hasn't reported yet."""
        import subprocess as _sp

        from prometheus.tasks.manager import get_task_manager

        record = get_task_manager().get_task(task_id)
        if record is None:
            return JSONResponse(status_code=404, content={"error": "no such task"})
        report = _load_coding_report(record.output_file)
        if report is None:
            return {"ready": False, "diff": "", "branch": None, "reason": "the run has not reported yet"}
        sandbox_root = report.get("sandbox_root")
        if not isinstance(sandbox_root, str) or not sandbox_root:
            return JSONResponse(status_code=422, content={"error": "report has no sandbox_root"})
        # No branch, no artifact — and therefore no diff to show.
        #
        # The diff range is HEAD~1..HEAD, which assumes _commit_artifact left an artifact commit on
        # top of the base. A run that died BEFORE creating its branch (the report is then
        # failed_error with a sandbox_root and no `branch`) leaves a clone sitting on the source
        # repo's tip, so that range resolves to THE SOURCE REPO'S LAST COMMIT — somebody else's
        # work, returned as this run's artifact with ready:true.
        #
        # Observed 2026-09-18 on task aa0db5661 (run c16ac96c9, which failed at `git checkout -b`
        # because the sandbox image had no git): the range yielded ` LOOP.md | 3 +--`, a human's
        # commit from 2026-07-10. A wrong answer delivered confidently is worse than no answer, so
        # this returns the not-ready shape instead — with a `reason`, because "finished with no
        # artifact" and "still running" are different facts that both render as not-ready.
        branch = report.get("branch")
        if not isinstance(branch, str) or not branch:
            return {
                "ready": False,
                "diff": "",
                "branch": None,
                "reason": "the run produced no artifact branch",
            }
        root = Path(sandbox_root).resolve()
        coding_root = _coding_sandbox_root()
        if not (root == coding_root or root.is_relative_to(coding_root)) or not (root / ".git").is_dir():
            return JSONResponse(status_code=422, content={"error": "sandbox path is not a coding repo"})
        try:
            proc = _sp.run(
                ["git", "-C", str(root), "--no-pager", "diff", "HEAD~1..HEAD"],
                capture_output=True, text=True, timeout=20,
            )
        except (OSError, _sp.SubprocessError) as exc:
            return JSONResponse(status_code=500, content={"error": f"git diff failed: {exc}"})
        diff = proc.stdout or ""
        truncated = len(diff) > _CODING_DIFF_CAP
        if truncated:
            diff = diff[:_CODING_DIFF_CAP]
        return {
            "ready": True,
            "branch": branch,
            "diff": diff,
            "truncated": truncated,
        }

    # ── Kanban (Projects + Stories board — Beacon Desktop) ──────────
    #
    # Daemon-backed projects/stories store (prometheus.kanban). Mirrors the
    # Beacon web app's model so a client pointed at this daemon shares state.
    # snake_case out; `labels` is a list; timestamps are epoch seconds.

    @app.get("/api/projects")
    async def list_projects():
        from prometheus.kanban import get_kanban_store

        return get_kanban_store().list_projects()

    @app.post("/api/projects")
    async def create_project(body: dict):
        from prometheus.kanban import get_kanban_store

        name = str(body.get("name", "")).strip()
        if not name:
            return JSONResponse(status_code=400, content={"error": "name is required"})
        project = get_kanban_store().create_project(
            name=name,
            description=(body.get("description") or None),
            color=str(body.get("color") or "#58a6ff"),
        )
        return JSONResponse(status_code=201, content={"ok": True, "project": project})

    @app.put("/api/projects/{project_id}")
    async def update_project(project_id: str, body: dict):
        from prometheus.kanban import get_kanban_store

        if "name" in body and not str(body["name"]).strip():
            return JSONResponse(status_code=400, content={"error": "name cannot be empty"})
        fields = {k: body[k] for k in ("name", "description", "color") if k in body}
        updated = get_kanban_store().update_project(project_id, **fields)
        if updated is None:
            return JSONResponse(status_code=404, content={"error": "project not found"})
        return {"ok": True, "project": updated}

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str):
        from prometheus.kanban import get_kanban_store

        if not get_kanban_store().delete_project(project_id):
            return JSONResponse(status_code=404, content={"error": "project not found"})
        return {"ok": True, "id": project_id}

    @app.get("/api/stories")
    async def list_stories(project_id: str | None = None):
        from prometheus.kanban import get_kanban_store

        return get_kanban_store().list_stories(project_id=project_id)

    @app.post("/api/stories")
    async def create_story(body: dict):
        from prometheus.kanban import STORY_PRIORITIES, STORY_STATUSES, get_kanban_store

        story_id = str(body.get("story_id", "")).strip()
        title = str(body.get("title", "")).strip()
        if not story_id or not title:
            return JSONResponse(status_code=400, content={"error": "story_id and title are required"})
        status = str(body.get("status") or "todo")
        priority = str(body.get("priority") or "medium")
        if status not in STORY_STATUSES:
            return JSONResponse(status_code=400, content={"error": f"invalid status: {status!r}"})
        if priority not in STORY_PRIORITIES:
            return JSONResponse(status_code=400, content={"error": f"invalid priority: {priority!r}"})
        labels = body.get("labels")
        story = get_kanban_store().create_story(
            story_id=story_id,
            title=title,
            project_id=(body.get("project_id") or None),
            description=(body.get("description") or None),
            status=status,
            priority=priority,
            assigned_agent=(body.get("assigned_agent") or None),
            labels=labels if isinstance(labels, list) else [],
            position=float(body.get("position") or 0),
        )
        return JSONResponse(status_code=201, content={"ok": True, "story": story})

    @app.put("/api/stories/{story_pk}")
    async def update_story(story_pk: str, body: dict):
        from prometheus.kanban import STORY_PRIORITIES, STORY_STATUSES, get_kanban_store

        if "status" in body and str(body["status"]) not in STORY_STATUSES:
            return JSONResponse(status_code=400, content={"error": f"invalid status: {body['status']!r}"})
        if "priority" in body and str(body["priority"]) not in STORY_PRIORITIES:
            return JSONResponse(status_code=400, content={"error": f"invalid priority: {body['priority']!r}"})
        allowed = (
            "project_id", "story_id", "title", "description", "status",
            "priority", "assigned_agent", "blocked_reason", "labels", "position",
        )
        fields = {k: body[k] for k in allowed if k in body}
        updated = get_kanban_store().update_story(story_pk, **fields)
        if updated is None:
            return JSONResponse(status_code=404, content={"error": "story not found"})
        return {"ok": True, "story": updated}

    @app.delete("/api/stories/{story_pk}")
    async def delete_story(story_pk: str):
        from prometheus.kanban import get_kanban_store

        if not get_kanban_store().delete_story(story_pk):
            return JSONResponse(status_code=404, content={"error": "story not found"})
        return {"ok": True, "id": story_pk}

    @app.post("/api/stories/reorder")
    async def reorder_stories(body: dict):
        from prometheus.kanban import STORY_STATUSES, get_kanban_store

        items = body.get("items")
        if not isinstance(items, list):
            return JSONResponse(
                status_code=400,
                content={"error": "items (list of {id, position, status}) is required"},
            )
        for item in items:
            st = str((item or {}).get("status", ""))
            if st and st not in STORY_STATUSES:
                return JSONResponse(status_code=400, content={"error": f"invalid status: {st!r}"})
        get_kanban_store().reorder_stories(items)
        return {"ok": True, "count": len(items)}

    @app.post("/api/stories/{story_pk}/dispatch")
    async def dispatch_story(story_pk: str, body: dict, request: Request):
        """Send a story's task to a gateway session, then stamp it in-progress.

        Reuses the same ws_bridge path as POST /api/chat/send. Matches the web
        semantics: if no bridge is wired, 503 WITHOUT stamping (the task did not
        actually go out)."""
        # Paused (engine/pause.py): nothing new runs, and the message is not kept to run on resume.
        if (refusal := paused_response(request)) is not None:
            return refusal
        from prometheus.kanban import get_kanban_store

        store = get_kanban_store()
        story = store.get_story(story_pk)
        if story is None:
            return JSONResponse(status_code=404, content={"error": "story not found"})
        session_key = str(body.get("session_key", "")).strip()
        if not session_key:
            return JSONResponse(status_code=400, content={"error": "session_key is required"})
        # This writes a user turn into session_key: a device may do that only in its own.
        if not _access.admit(_scope(request), session_key):
            return _unknown_session()

        bridge = getattr(app.state, "ws_bridge", None)
        if bridge is None or not hasattr(bridge, "dispatch_user_message"):
            return JSONResponse(
                status_code=503,
                content={"error": "chat dispatch unavailable — ws_bridge not wired; story NOT dispatched"},
            )

        parts = [f"**Task: {story.get('title', '')}**"]
        if story.get("description"):
            parts.append(str(story["description"]))
        if story.get("story_id"):
            parts.append(f"_Task ID: {story['story_id']}_")
        await bridge.dispatch_user_message(session_key, "\n".join(parts), client_msg_id=None)

        updated = store.mark_dispatched(story_pk, session_key)
        return {"ok": True, "story": updated, "session_key": session_key}

    @app.post("/api/stories/{story_pk}/undispatch")
    async def undispatch_story(story_pk: str):
        from prometheus.kanban import get_kanban_store

        updated = get_kanban_store().undispatch(story_pk)
        if updated is None:
            return JSONResponse(status_code=404, content={"error": "story not found"})
        return {"ok": True, "story": updated}

    # ── Pause everything (Beacon iOS Piece 17; web/pause_routes.py) ─────────
    register_pause_routes(app, devices=_devices_or_create)

    # ── Outside-agent handoffs & per-project egress policy (Track 2, operator-only) ──
    from prometheus.config.paths import get_data_dir as _get_data_dir
    from prometheus.web.handoffs_routes import register_handoffs_routes

    register_handoffs_routes(
        app,
        config_provider=lambda: config,
        data_dir=_get_data_dir(),
    )

    # ── Blackboard protocol v0 routes (blackboard/0 §8, D22; off by default) ──
    from prometheus.web.blackboard_routes import register_blackboard_routes

    register_blackboard_routes(
        app,
        config_provider=lambda: config,
        data_dir=_get_data_dir(),
        devices_provider=_devices_or_create,
    )

    # ── Declarative Bots roster routes (WP-X.48, operator-only) ──
    from prometheus.web.bots_routes import register_bots_routes

    register_bots_routes(
        app,
        config_provider=lambda: config,
    )

    # ── OpenAI-compatible surface (item 2, 2026-09-01) ─────────────────────
    # Registered BEFORE the static catch-all below, like every route.
    from prometheus.web.openai_api import register_openai_routes

    register_openai_routes(
        app,
        config=config,
        model_catalog=_model_catalog,
        resolve_model_target=lambda key: _resolve_model_target(key, config),
    )

    # ── Pairing requests (docs/PAIRING-APPROVAL-API.md) ────────────────────
    # A new device asks to join, the owner approves, a scoped token arrives sealed. Registered BEFORE the
    # static catch-all, like every route; three of the six are public (web/public_routes.py).
    from prometheus.web.pairing_routes import register_pairing_routes

    register_pairing_routes(
        app, config=config, devices=_devices_or_create, auth_on=lambda: bool(_api_token))

    # ── Owner codes (oara pair --owner): a Beacon on another computer becomes the owner's own device ────
    # Minted by the global token from this host only, redeemed on one public route (web/owner_code_routes.py).
    from prometheus.web.owner_code_routes import register_owner_code_routes

    register_owner_code_routes(
        app, config=config, devices=_devices_or_create, auth_on=lambda: bool(_api_token))

    # ── Network mode and discovery (GET/PUT /api/network; docs/PAIRING-APPROVAL-API.md 2.2) ────
    # Read by anyone with a token, changed only by an operator. The launcher sets resolved_bind, config_path
    # and advertiser on app.state; the route says so where one is absent instead of guessing.
    from prometheus.web.network_routes import register_network_routes

    register_network_routes(app, auth_on=lambda: bool(_api_token))

    # ── Provider, model and API key after setup (GET/PUT /api/model, POST /api/model/check-key) ────
    # The same shape as /api/network: the operator's, saved to the config file and applied on restart.
    from prometheus.web.model_routes import register_model_routes

    register_model_routes(app, auth_on=lambda: bool(_api_token))

    # ── Pieces: the services Prometheus connects out to (GET /api/pieces; docs/contracts/pieces.md) ────
    # The owner's fleet view, read from the pieces table in devices.db. Operator only.
    from prometheus.web.pieces_routes import register_pieces_routes

    register_pieces_routes(app, devices=_devices_or_create, auth_on=lambda: bool(_api_token))

    # ── Chat projects: a named folder with instructions, conversations filed in it (docs/design/chat-projects.md) ──
    # Owner for everything; a chat-only device sees only the projects its own sessions are in.
    from prometheus.web.chat_projects_routes import register_chat_projects_routes

    register_chat_projects_routes(
        app, config=config, conversation_store=_conversation_store, devices=_devices_or_create,
        is_owner=lambda request: _scope(request).unrestricted,
        owned_ids=lambda request: _access.owned_ids(_scope(request)),
        session_exists=lambda sid: session_exists(session_mgr, _conversation_store(), sid),
    )

    # ── Speech: a reply read aloud through the voice box (docs/design/speech-route.md) ────
    # The owner's and chat-only devices', like chat (web/route_access.py). The launcher lets the reply holder hear
    # the bridge's frames (speech_routes.attach_bridge).
    from prometheus.web.speech_routes import register_speech_routes

    register_speech_routes(app, config=config, devices=_devices, auth_on=lambda: bool(_api_token))

    # The voice box's runtime settings (voice, speed, engine...): the OWNER's only (OPERATOR_ONLY in route_access).
    from prometheus.web.speech_settings_routes import register_speech_settings_routes

    register_speech_settings_routes(app)

    # PUT /api/soul: the owner edits or creates SOUL.md, with a backup and an audit row (web/soul_routes.py).
    # OPERATOR_ONLY in route_access; the GET is in the Persona block above.
    from prometheus.web.soul_routes import register_soul_routes

    register_soul_routes(app, cap=SOUL_MAX_BYTES)

    # Where speech-to-text and text-to-speech go, and their keys: the OWNER's only (OPERATOR_ONLY in route_access).
    from prometheus.web.speech_backends_routes import register_speech_backends_routes

    register_speech_backends_routes(app)

    # The Pillars settings page: mode and reads_messages for each local pillar, switched live (capability
    # `pillars`). The OWNER's only (OPERATOR_ONLY in route_access); the launcher sets app.state.shadow_slot.
    from prometheus.web.pillars_routes import register_pillars_routes

    register_pillars_routes(app)

    # Owner-only media generation proxy (/api/media/providers, /api/media/generate):
    # lets local companion apps (e.g. OAra Studio) generate images/video through Prometheus's
    # xAI OAuth subscription or provider API keys without ever reading credential files.
    from prometheus.web.media_proxy_routes import register_media_proxy_routes

    register_media_proxy_routes(
        app,
        config=lambda: app.state.config if isinstance(getattr(app.state, "config", None), dict) else config,
        devices=_devices_or_create)

    # ── Voice events: wake / PTT envelopes from the OAra Voice front ends (Phase 1) ────
    # One door for every node; the origin comes from the credential (permissions/origins.py).
    from prometheus.web.voice_events import register_voice_event_route

    register_voice_event_route(
        app, config=config, devices=_devices_or_create,
        admit=lambda request, sid: _access.mint(_scope(request), sid),
    )

    # ── Git status of a conversation's work folder (capability git/1; contract: Beacon's git-status.md) ────
    # Read-only, owner only (web/route_access.py); the launcher lets the watcher hear the bridge's frames.
    from prometheus.web.git_routes import register_git_routes

    register_git_routes(app, config=config, conversation_store=_conversation_store)

    # ── Tool groups a chat's next run is offered (capability toolsets; Beacon's R1) ────
    # Read-only; the operator, and a scoped device for its own sessions (the session path guard answers 404 for others).
    from prometheus.web.toolsets_routes import register_toolsets_routes

    register_toolsets_routes(
        app, devices=_devices, mcp_definitions=_mcp_all_definitions,
        is_operator=lambda request: _scope(request).unrestricted,
    )

    # ── Extensions: out-of-process companion services (OAra Gym, OAra Voice; docs/design/extension-hooks.md) ──
    # Operator only (web/route_access.py); read and control URLs stay strictly separated.
    from prometheus.web.extension_routes import register_extension_routes

    ext_reg = register_extension_routes(
        app,
        config=config,
        telemetry_db_path=lambda: (
            Path(getattr(telemetry, "db_path", DEFAULT_DB_PATH)) if telemetry is not None else None
        ),
    )
    app.state.extension_registry = ext_reg
    _ext_gate = getattr(app.state.approval_queue, "_security_gate", None)
    if _ext_gate is not None and hasattr(_ext_gate, "attach_extension_registry"):
        _ext_gate.attach_extension_registry(ext_reg)

    # ── Static files (must be last — catch-all) ─────────────────────

    if static_dir:
        static_path = Path(static_dir)

        if static_path.exists():
            app.mount(
                "/",
                _HttpOnlyStaticFiles(
                    directory=str(static_path),
                    html=True,
                    security_headers=lambda scope: _static_security_headers(config, scope),
                ),
                name="static",
            )

    return app


def _request_host(scope) -> str | None:
    """``host:ws_port`` for this request, or None when there is no Host.

    Only the HOSTNAME is taken from the header — the port is the daemon's
    configured one — so a forged Host can name a different machine but
    never a different port, and the browser will only honour it for a
    page it already loaded from that host.
    """
    for k, v in (scope.get("headers") or ()):
        if k == b"host":
            hostname = v.decode("latin-1").split(":")[0].strip()
            return hostname or None
    return None


def _static_security_headers(config: dict[str, Any], scope=None) -> list[tuple[bytes, bytes]]:
    """Response headers for the bundled Mission Control page.

    WHY THIS EXISTS. ``web/static/index.html`` is the only UI this daemon
    ships, it is mounted as a catch-all at ``/`` on the authenticated API,
    and it held the bearer token in ``localStorage`` with **no** Content
    Security Policy of any kind. Anything that ever managed to run a script
    in that origin could read the token and then drive every REST route the
    token opens — which on this daemon includes ``bash``. The page renders
    agent-adjacent data (feed events, skill names, memory files), so "a
    script never lands here" was a hope, not a property.

    ``script-src 'self'`` is only expressible because the inline ``<script>``
    and the nine ``on*=""`` handlers moved out to ``app.js``; ``style-src
    'self'`` likewise, because the inline ``<style>`` and five ``style=``
    attributes moved to ``app.css``. Ordering matters — a CSP added while
    the page was still inline would have had to allow ``'unsafe-inline'``
    for both, which is close to no policy at all.

    ``connect-src`` has to name the WebSocket bridge, which listens on its
    OWN port, so the configured ``web.ws_port`` is read here rather than
    assumed.

    ⚠ KNOWN, PRE-EXISTING, NOT FIXED HERE: ``app.js`` hardcodes ``:8010``
    for that bridge instead of learning it, so a deployment with a custom
    ``web.ws_port`` already had a dead live-feed before this change. The
    port is not published on any API surface, so teaching the page to
    discover it is a wire-contract change, not a header change. This policy
    names the CONFIGURED port — the correct one — rather than encoding the
    page's bug into a security control.
    """
    ws_port = int((config.get("web") or {}).get("ws_port", 8010) or 8010)
    # The bridge is always the SAME HOST as the page, on its own port, so the
    # host comes from this request rather than a wildcard. `ws://*:PORT` would
    # have been simpler and would also have let an injected script open a
    # socket to attacker.example:PORT and stream the page out — the one thing
    # connect-src exists to stop.
    host = _request_host(scope) if scope is not None else None
    ws_sources = (
        f"ws://{host}:{ws_port} wss://{host}:{ws_port}" if host else "'none'"
    )
    # Relayed by `tailscale serve` (web/tailscale_serve.py): the page is on the tailnet name over TLS, and its
    # socket is the bridge's Serve port there, nothing plain.
    from prometheus.web.tailscale_serve import came_through_serve

    serve = came_through_serve(scope) if scope is not None else None
    if serve is not None:
        ws_sources = f"wss://{serve.name}:{serve.ws_port}"
    policy = "; ".join((
        "default-src 'self'",
        "script-src 'self'",
        "style-src 'self'",
        "img-src 'self' data:",
        f"connect-src 'self' {ws_sources}",
        # Nothing here loads a plugin, embeds a frame, submits a form, or
        # wants a <base> — so each is denied outright rather than scoped.
        "object-src 'none'",
        "frame-ancestors 'none'",
        "form-action 'none'",
        "base-uri 'none'",
    ))
    return [
        (b"content-security-policy", policy.encode()),
        # A JSON or markdown body must never be sniffed into script.
        (b"x-content-type-options", b"nosniff"),
        # frame-ancestors covers modern browsers; this covers the rest.
        (b"x-frame-options", b"DENY"),
        # The URL can carry a session id; do not hand it to another origin.
        (b"referrer-policy", b"no-referrer"),
    ]


class _HttpOnlyStaticFiles(StaticFiles):
    """StaticFiles that declines non-HTTP scopes instead of asserting.

    The static mount is a catch-all at "/", so it receives EVERY request the
    routes did not claim — including WebSocket handshakes. Upstream StaticFiles
    opens with ``assert scope["type"] == "http"``, so a WS connection to the
    REST port raised AssertionError, surfaced as an unhandled ASGI exception and
    an HTTP 500, and the client retried forever. On 2026-08-02 that was 11,915
    tracebacks in two days (~9/min) — enough noise to make the log useless for
    detecting anything else.

    The misrouted client is the underlying bug and is tracked separately. This
    only stops the server turning a wrong-port connection into an unhandled
    exception: WebSocket scopes get a clean close, other non-HTTP scopes are
    declined quietly.

    Close code 1002 is "protocol error" — accurate here, since the peer spoke
    WebSocket to an endpoint that only serves HTTP.
    """

    def __init__(self, *args, security_headers=None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        #: ``scope -> [(name, value)]``. A callable rather than a fixed list
        #: because connect-src names this request's own host.
        self._security_headers = security_headers

    async def __call__(self, scope, receive, send) -> None:  # type: ignore[override]
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1002})
            return
        if scope["type"] != "http":
            return

        async def _send(message):
            # Injected on the response START so it covers every file this
            # mount serves — the page, app.js, app.css and any 404 — rather
            # than only the paths someone remembered to decorate.
            if message["type"] == "http.response.start" and self._security_headers:
                message = dict(message)
                message["headers"] = (
                    list(message.get("headers") or [])
                    + list(self._security_headers(scope))
                )
            await send(message)

        await super().__call__(scope, receive, _send)


def _sanitize_config(config: dict[str, Any]) -> dict[str, Any]:
    """Remove secrets from config before exposing via API."""
    import copy
    safe = copy.deepcopy(config)

    secret_keys = {"token", "api_key", "secret", "password", "credential"}
    def _redact(d: dict) -> None:
        for k, v in list(d.items()):
            if isinstance(v, dict):
                _redact(v)
            elif isinstance(v, str) and any(s in k.lower() for s in secret_keys):
                d[k] = "***REDACTED***"

    _redact(safe)
    return safe


async def start_web(app: FastAPI, host: str = DEFAULT_BIND, port: int = 8005,
                    config: dict[str, Any] | None = None, *, tls: Any = None) -> None:
    """Start the FastAPI server using uvicorn, listening on *host*.

    *host* is whatever the daemon resolved from ``--bind`` /
    ``PROMETHEUS_WEB_BIND`` / ``web.bind`` (web/bind.py). A loopback *host* also
    puts the Host-header check in front of the app (DNS rebinding, see
    web/loopback.py); any other host is left unrestricted, as before.

    *config* is the daemon's configuration, read only for ``web.trusted_proxies``: forwarded headers are
    ignored unless a proxy is named there (web/serving.py says why). The server is published as
    ``app.state.http_server`` so a caller that needs to stop it cleanly can.

    FIRSTLIGHT FL-1 note, verified by mutation: uvicorn's
    ``capture_signals()`` looks like it steals SIGTERM/SIGINT from the
    embedding daemon, but on uvicorn >=0.29 it captures, shuts itself
    down, RESTORES the previous handlers, and RE-RAISES the signal — so
    the daemon's own handler still fires and no override is needed here.
    (The actual FL-1 thief was the embedded cron scheduler's
    ``loop.add_signal_handler`` registration — one callback per signal
    per loop, last wins.) A suppression override was tried and removed:
    with cron fixed, mutating it back to plain ``uvicorn.Server`` changed
    nothing, and machinery whose absence no test can detect is machinery
    that rots. The property that matters — a real daemon exits promptly
    on SIGTERM and SIGINT — is pinned end-to-end by
    ``tests/test_daemon_shutdown.py``, which catches a regression in ANY
    component of the chain, this one included.
    """
    import uvicorn

    from prometheus.web.serving import serve_config

    server = uvicorn.Server(serve_config(app, host, port, config, tls=tls))
    # The home-network TLS listener is a second server over the same app (pairing PR 5); it never replaces
    # the plain one a caller stops or asks for its port.
    if tls is None:
        app.state.http_server = server
    else:
        app.state.https_server = server
    try:
        await server.serve()
    except asyncio.CancelledError:
        # The daemon stops the web bridge by cancelling its task. Cancelled mid-serve, uvicorn never runs its own
        # shutdown, so lifespan.shutdown is never sent: the app's shutdown handlers would run only when asyncio.run
        # cancels the orphaned lifespan task at teardown, which uvicorn logs as a CancelledError traceback at ERROR.
        # Shut it down properly here (bounded by timeout_graceful_shutdown), then let the cancel go on.
        if server.started:
            server.should_exit = True
            await server.shutdown()
        raise
