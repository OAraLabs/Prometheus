"""Which routes a SCOPED device may use: one allowlist, default-deny, and the table that keeps it honest.

WHY THIS EXISTS
---------------
A device that was approved through ``POST /api/pair/requests`` holds a *scoped* token (``identity.is_operator``
is false). #692 scoped what that token can see in the session routes and left every other route open to any
valid token, so an approved phone could list every session's pending tool calls and approve them with a
persistent grant, create and run cron jobs (outside the shell floor, with the daemon's environment), and
overwrite provider keys. An independent review found it; ``tests/test_scoped_devices_default_deny.py`` has each
exploit.

THE RULE
--------
The bearer middleware (``web/server.py``) answers ``403 operator_only`` for a scoped token on any route that is
not in :data:`SCOPED_ALLOWED`. It is DEFAULT-DENY: a route added tomorrow, a method nobody listed, an unknown
path, ``/v1/*``, are all refused to a scoped device without anyone remembering to refuse them. The status is 403,
not 401, because the token is valid and a client that read 401 as "my token died" would throw away a healthy
credential.

What a scoped device is: a chat client for its own conversations. It may use hello; its own device (list itself,
sign itself out, its push and live-activity registration); chat; its own sessions (``SessionAccess`` already
answers 404 for anyone else's); and see and DENY the tool calls of ITS OWN sessions. It never approves one: only
the owner does (the handler answers 403), so whatever sits behind a device token cannot sanction a call the gate
stopped for the owner to see. Everything else is the operator's: the global token or an owner device.

Two things are deliberately wider, because the computer-use door already decided them (docs/design, W3):

* the desktop-task STOP is open to every valid token, because a stop can only end a task;
* a device an operator has MARKED for computer use is "a person", and :data:`MARKED_DEVICE_ALLOWED` is what that
  mark buys on REST (start and read a task, bind a session's computer, mark another device, and answer a desktop
  prompt). An unmarked device is denied those like everything else. The mark is the operator's explicit grant;
  an approved phone does not get it by being approved.

The handlers behind four of these routes add their own narrowing, because a route-level allow cannot say "own":
``/api/approvals*`` (own sessions' requests, no persistent or widened grant, no ``all``), the device routes
(own device only), and the activity route (own sessions only).

THE TABLE
---------
Default-deny makes a forgotten route SAFE; it does not make it VISIBLE. :data:`OPERATOR_ONLY` therefore lists,
explicitly, every other route the app registers, and ``tests/test_route_access.py`` fails when a registered route
is in no class, when a class names a route that does not exist, and when a route is in two. A new route has to be
classified on purpose. ``SCOPED_ALLOWED`` is also written out in that test, so widening what an approved phone can
do shows up as a changed line there.

Matching is the one ``web/public_routes.py`` uses: an exact method and path, where ``{name}`` is exactly one
non-empty path segment. ``HEAD`` is judged as the ``GET`` Starlette would run, and one trailing slash is the route
it redirects to.

Source: novel code for Prometheus, 2026-10-09.
"""

from __future__ import annotations

import re as _re
from collections.abc import Callable

from prometheus.web.public_routes import _matches

#: Open by design and not under the bearer prefixes at all (the dashboard page and the health probe).
OUTSIDE_THE_GATE: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/"),
    ("GET", "/health"),
})

#: What a scoped device may use. Exact, and written out in full in tests/test_route_access.py.
SCOPED_ALLOWED: frozenset[tuple[str, str]] = frozenset({
    # its own device
    ("GET", "/api/devices"),                              # lists itself only
    ("DELETE", "/api/devices/{device_id}"),               # signs itself out (another id is 403)
    ("PUT", "/api/devices/{device_id}/push"),             # its own registration (another id is refused)
    ("DELETE", "/api/devices/{device_id}/push"),
    ("POST", "/api/devices/{device_id}/activity"),        # for a session it owns
    ("DELETE", "/api/devices/{device_id}/activity"),
    ("PUT", "/api/devices/{device_id}/activity-start"),   # its own push-to-start token (another id is refused)
    ("DELETE", "/api/devices/{device_id}/activity-start"),
    # chat
    ("POST", "/api/chat"),
    ("POST", "/api/chat/send"),
    ("POST", "/api/chat/interrupt"),
    ("POST", "/api/chat/send-on"),                        # its own session's held messages (the handler checks)
    # its own sessions
    ("GET", "/api/sessions"),
    ("POST", "/api/sessions"),
    ("DELETE", "/api/sessions/{session_id}"),
    ("GET", "/api/sessions/{session_id}/messages"),
    ("GET", "/api/sessions/{session_id}/waiting"),        # waiting / held counts of its own session
    ("PUT", "/api/sessions/{session_id}/title"),
    ("PUT", "/api/sessions/{session_id}/pin"),
    ("GET", "/api/sessions/{session_id}/fork"),
    ("POST", "/api/sessions/{session_id}/fork"),
    ("GET", "/api/sessions/{session_id}/toolsets"),      # which tool groups its next run is offered (read-only)
    ("GET", "/api/events/recent"),
    ("GET", "/api/activity/recent"),                      # session-filtered for a scoped caller, like events
    ("POST", "/api/search"),
    # chat projects: only those its own sessions are in, as id and name (the handlers filter)
    ("GET", "/api/chat-projects"),
    ("GET", "/api/chat-projects/{project_id}"),
    # speech, with chat's limits: a session's reply only for a session it owns (the session path guard)
    ("GET", "/api/speech"),
    ("POST", "/api/speech/transcribe"),
    ("POST", "/api/speech/event"),                           # wake / PTT envelopes; origin from the credential
    ("POST", "/api/speech/speak"),
    ("GET", "/api/sessions/{session_id}/speech"),
    # desktop stop/cancel routes open to every valid token: can only end observation/action
    ("POST", "/api/computer/tasks/{task_id}/stop"),
    ("DELETE", "/api/computer/watches/{watch_id}"),
    # the tool calls of its own sessions: seen and denied. The approve route is listed for a desktop prompt, which
    # a device a person marked answers (the door's rule); the handler refuses a scoped device any other approval.
    ("GET", "/api/approvals"),
    ("GET", "/api/approvals/{request_id}"),               # one of them, by id; not its own is the 404 of none
    ("POST", "/api/approvals/{request_id}/approve"),
    ("POST", "/api/approvals/{request_id}/deny"),
    # whether everything is paused, and since when: never who or why (GET /api/status, operator-only, has those)
    ("GET", "/api/pause"),
})

#: What a device an operator MARKED for computer use may additionally do over REST (the door's W3 ruling: a marked
#: device is a person). The handlers still check the mark and session ownership themselves; this only lets a marked
#: device past the gate. An unmarked scoped device is denied these.
MARKED_DEVICE_ALLOWED: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/api/computer/apps"),
    ("POST", "/api/computer/tasks"),
    ("GET", "/api/computer/tasks/{task_id}"),
    ("POST", "/api/computer/watches"),
    ("GET", "/api/computer/watches"),
    ("GET", "/api/sessions/{session_id}/computer"),
    ("PUT", "/api/sessions/{session_id}/computer"),
    ("DELETE", "/api/sessions/{session_id}/computer"),
    ("PUT", "/api/devices/{device_id}/computer"),          # a person marks; a device un-marks only itself
})

#: What an UPLOAD-ONLY device (the browser extension's credential, ``DeviceStore.mint_uploader``) may use: this
#: and nothing else, not even what a chat client may. The route stays in OPERATOR_ONLY for every other scoped
#: device; this table is the one extra door, judged only for a token that is an upload-only device.
UPLOAD_ONLY_ALLOWED: frozenset[tuple[str, str]] = frozenset({
    ("POST", "/api/learning/live-upload"),
})

#: What a STUDIO-ONLY device (OAra Studio's credential, ``DeviceStore.mint_studio``) may use: this and nothing
#: else, not even what a chat client may. The media routes stay in OPERATOR_ONLY for every other scoped device.
#: Its media spend is metered per day (``web/media_proxy_routes.py``, ``web.studio_device``).
STUDIO_ONLY_ALLOWED: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/api/media/providers"),                     # which media providers are ready (no network)
    ("POST", "/api/media/generate"),                     # an image or a video; metered against the daily cap
    # Not the speech routes (speak, transcribe): Studio does not call them yet (it calls /api/speech/tts and
    # /stt, which the daemon does not have, and its captions need word timings transcribe does not return), and
    # speech is not metered. They join this table when Studio uses them and their spend is metered.
})

#: The slash commands a scoped device may type. A message that is a command is not a conversation turn and runs
#: with the OPERATOR's authority (``/gate off`` turns the permission gate off for the whole process, ``/revoke``
#: removes a grant, and a dozen read daemon-wide state), so a scoped device's chat is default-deny here too: this
#: is ``/help`` and the commands that act on the device's own session. Any other known command is answered with a
#: refusal in the chat and does nothing. An unknown ``/word`` is still just text for the agent.
SCOPED_SLASH_COMMANDS: frozenset[str] = frozenset({
    "help",
    "reset", "clear",                        # empty its own session's history
    "steer", "queue", "unqueue", "clearsteers",
    "ephemeral",                             # its own session's flag
})

#: Everything else the app registers: the operator's (the global token or an owner device). Listed so that a
#: new route cannot arrive unclassified; the middleware denies a scoped device these whether or not they are
#: listed. Includes the operator halves of the pairing routes, which also check ``is_operator`` themselves.
OPERATOR_ONLY: frozenset[tuple[str, str]] = frozenset({
    # /api/activity
    # /api/pause: pausing is the operator's; resuming is a person's (an owner device), which the handler checks
    ("PUT", "/api/pause"),
    ("DELETE", "/api/pause"),
    # /api/pillars: whether a local pillar runs and whether it reads the owner's messages (web/pillars_routes.py)
    ("GET", "/api/pillars"),
    ("PUT", "/api/pillars/{pillar_id}"),
    # /api/approvals
    ("GET", "/api/approvals/grants"),
    ("DELETE", "/api/approvals/grants/{grant_id}"),
    # /api/artifacts
    ("GET", "/api/artifacts"),
    ("GET", "/api/artifacts/{artifact_id}"),
    ("GET", "/api/artifacts/{artifact_id}/state"),
    ("PUT", "/api/artifacts/{artifact_id}/state/{key}"),
    ("DELETE", "/api/artifacts/{artifact_id}/state/{key}"),
    ("DELETE", "/api/artifacts/{artifact_id}/state"),
    ("GET", "/api/artifacts/{artifact_id}/versions"),
    ("GET", "/api/artifacts/{artifact_id}/versions/{version_id}"),
    ("POST", "/api/artifacts/{artifact_id}/versions/{version_id}/restore"),
    # /api/backends — reading, checking, adding, editing, testing and removing home machines (owner only)
    ("GET", "/api/backends"),
    ("POST", "/api/backends/check"),
    ("PUT", "/api/backends/{name}"),
    ("DELETE", "/api/backends/{name}"),
    ("POST", "/api/backends/{name}/probe"),
    ("POST", "/api/backends/{name}/test"),
    ("GET", "/api/backends/{name}/thinking"),
    ("PUT", "/api/backends/{name}/thinking"),
    ("POST", "/api/backends/{name}/thinking/check"),
    # /api/benchmarks
    ("POST", "/api/benchmarks/run"),
    # /api/chat
    ("POST", "/v1/chat/completions"),
    # /api/code
    ("POST", "/api/code"),
    ("GET", "/api/code/{task_id}"),
    ("GET", "/api/code/{task_id}/diff"),
    ("POST", "/api/code/{task_id}/inject"),
    ("POST", "/api/code/{task_id}/pause"),
    ("POST", "/api/code/{task_id}/resume"),
    ("POST", "/api/code/{task_id}/stop"),
    # /api/computer
    # /api/config
    ("GET", "/api/config"),
    # /api/cron
    ("GET", "/api/cron"),
    ("POST", "/api/cron"),
    ("DELETE", "/api/cron/{name}"),
    ("PUT", "/api/cron/{name}"),
    ("POST", "/api/cron/{name}/run"),
    # /api/devices
    ("POST", "/api/devices"),
    ("PUT", "/api/devices/{device_id}/origin"),            # the operator declares what a voice node IS
    # /api/restart: the daemon restarts itself to apply a saved setting (Beacon's v0.4 spec, 2.4)
    ("POST", "/api/restart"),
    # /api/documents
    ("GET", "/api/documents"),
    ("GET", "/api/documents/content"),
    ("PUT", "/api/documents/content"),
    ("POST", "/api/documents/edit"),
    ("POST", "/api/documents/suggest"),
    # /api/files
    ("GET", "/api/files"),
    ("GET", "/api/files/read"),
    # /api/integrations
    ("GET", "/api/integrations/computer"),
    ("POST", "/api/integrations/computer/probe"),
    # /api/lcm
    ("GET", "/api/lcm/{session_id}"),
    # /api/learning
    ("POST", "/api/learning/live-upload"),
    ("GET", "/api/learning/skill-drafts"),
    ("GET", "/api/learning/skill-drafts/{draft_id}"),
    ("POST", "/api/learning/skill-drafts/{draft_id}/accept"),
    ("POST", "/api/learning/skill-drafts/{draft_id}/reject"),
    ("POST", "/api/learning/video-ingest"),
    ("POST", "/api/learning/video-ingest/upload"),
    # /api/mcp
    ("GET", "/api/mcp/servers"),
    ("POST", "/api/mcp/servers"),
    ("DELETE", "/api/mcp/servers/{name}"),
    ("PATCH", "/api/mcp/servers/{name}"),
    ("POST", "/api/mcp/servers/{name}/oauth/start"),
    ("POST", "/api/mcp/servers/{name}/oauth/complete"),
    ("DELETE", "/api/mcp/servers/{name}/oauth"),
    # /api/media
    ("GET", "/api/media"),
    # /api/media/providers & /api/media/generate — owner-only media generation proxy (uses daemon's xAI OAuth / API keys)
    ("GET", "/api/media/providers"),
    ("POST", "/api/media/generate"),
    # /api/memory
    ("GET", "/api/memory/current"),
    ("PUT", "/api/memory/current"),
    # /api/model — the daemon's own provider, model and key (after setup); the owner's, saved and applied on restart
    ("GET", "/api/model"),
    ("PUT", "/api/model"),
    ("POST", "/api/model/check-key"),
    ("GET", "/api/model/thinking"),
    ("PUT", "/api/model/thinking"),
    ("POST", "/api/model/thinking/check"),
    # /api/models
    ("GET", "/api/models"),
    # a model name the owner adds to (or takes off) a cloud preset's picker list; saved to prometheus.yaml
    # (web/model_choices.py). A session still picks only from the list; a phone never lengthens it.
    ("POST", "/api/models/{preset}/choices"),
    ("DELETE", "/api/models/{preset}/choices/{model:path}"),
    ("GET", "/v1/models"),
    # /api/workers/model — the operator's one choice for every spawned worker's
    # route (tasks/worker_settings.py); a phone does not set it.
    ("GET", "/api/workers/model"),
    ("PUT", "/api/workers/model"),
    # /api/network
    ("GET", "/api/network"),
    ("PUT", "/api/network"),
    # /api/packs
    ("GET", "/api/packs"),
    # /api/pieces — the fleet view of the services Prometheus connects out to (docs/contracts/pieces.md);
    # approving one is the owner's, and so is seeing them.
    ("GET", "/api/pieces"),
    ("POST", "/api/pieces/probe"),
    ("POST", "/api/pieces/{piece_id}/approve"),
    ("POST", "/api/pieces/{piece_id}/deny"),
    ("POST", "/api/pieces/{piece_id}/ignore"),
    ("DELETE", "/api/pieces/{piece_id}"),
    # /api/pair
    ("GET", "/api/pair/requests"),
    ("POST", "/api/pair/requests/{request_id}/approve"),
    ("POST", "/api/pair/requests/{request_id}/deny"),
    # minting an owner code: the handler narrows further, to the global token from this host
    ("POST", "/api/pair/owner-codes"),
    ("GET", "/api/pair/owner-codes/{code_id}"),
    ("DELETE", "/api/pair/owner-codes/{code_id}"),
    # /api/pairs
    ("GET", "/api/pairs"),
    # /api/paperclip
    ("POST", "/api/paperclip/wake"),
    # /api/profiles
    ("GET", "/api/profiles"),
    ("PUT", "/api/profiles/active"),
    ("PUT", "/api/devices/{device_id}/profile"),     # holds a device to a profile; never the held device
    # /api/project-file
    ("GET", "/api/project-file"),
    ("PUT", "/api/project-file"),
    # /api/projects
    ("GET", "/api/projects"),
    ("POST", "/api/chat-projects"),
    ("GET", "/api/chat-project-suggestions"),
    ("GET", "/api/chat-projects/{project_id}/instructions"),
    ("PUT", "/api/chat-projects/{project_id}/instructions"),
    ("GET", "/api/chat-projects/{project_id}/files"),
    ("GET", "/api/chat-projects/{project_id}/files/{name}"),
    ("PUT", "/api/chat-projects/{project_id}/files/{name}"),
    ("DELETE", "/api/chat-projects/{project_id}/files/{name}"),
    ("PUT", "/api/chat-projects/{project_id}"),
    ("DELETE", "/api/chat-projects/{project_id}"),
    ("PUT", "/api/sessions/{session_id}/project"),
    ("POST", "/api/projects"),
    ("DELETE", "/api/projects/{project_id}"),
    ("PUT", "/api/projects/{project_id}"),
    # /api/providers
    ("GET", "/api/providers/keys"),
    ("PUT", "/api/providers/keys/{service_id}"),
    ("DELETE", "/api/providers/xai/oauth"),
    ("GET", "/api/providers/xai/oauth"),
    ("POST", "/api/providers/xai/oauth/login"),
    # /api/sentinel
    ("GET", "/api/sentinel"),
    # /api/sessions
    ("GET", "/api/sessions/{session_id}/checkpoints"),
    ("GET", "/api/sessions/{session_id}/checkpoints/{checkpoint_id}"),
    ("GET", "/api/sessions/{session_id}/git"),
    ("POST", "/api/sessions/{session_id}/checkpoints/{checkpoint_id}/restore"),
    ("DELETE", "/api/sessions/{session_id}/model"),
    ("GET", "/api/sessions/{session_id}/model"),
    ("POST", "/api/sessions/{session_id}/model"),
    ("GET", "/api/sessions/{session_id}/profile"),
    ("PUT", "/api/sessions/{session_id}/profile"),
    ("POST", "/api/sessions/{session_id}/purge"),
    ("GET", "/api/sessions/{session_id}/purge-preview"),
    ("DELETE", "/api/sessions/{session_id}/workspace"),
    ("GET", "/api/sessions/{session_id}/workspace"),
    ("PUT", "/api/sessions/{session_id}/workspace"),
    # /api/skills
    ("GET", "/api/skills"),
    ("GET", "/api/skills/list"),
    ("GET", "/api/skills/{name}"),
    ("DELETE", "/api/skills/{name}/pin"),
    ("POST", "/api/skills/{name}/pin"),
    # /api/soul — the persona every prompt carries (SOUL.md); the owner's to read and to change
    ("GET", "/api/soul"),
    ("PUT", "/api/soul"),
    # /api/status
    ("GET", "/api/status"),
    # /api/speech/settings — the voice box's runtime settings, the same for every device: the owner's to change
    ("GET", "/api/speech/settings"),
    ("PUT", "/api/speech/settings"),
    # /api/speech/backends — where speech-to-text and text-to-speech go, and their keys: the owner's to set
    ("GET", "/api/speech/backends"),
    ("PUT", "/api/speech/backends"),
    ("POST", "/api/speech/backends/{backend_id}/test"),
    # /api/stories
    ("GET", "/api/stories"),
    ("POST", "/api/stories"),
    ("POST", "/api/stories/reorder"),
    ("DELETE", "/api/stories/{story_pk}"),
    ("PUT", "/api/stories/{story_pk}"),
    ("POST", "/api/stories/{story_pk}/dispatch"),
    ("POST", "/api/stories/{story_pk}/undispatch"),
    # /api/tasks
    ("GET", "/api/tasks"),
    ("GET", "/api/tasks/{task_id}"),
    ("POST", "/api/tasks/{task_id}/stop"),
    # /api/extensions (out-of-process Extensions: OAra Gym, OAra Voice — operator only)
    ("GET", "/api/extensions"),
    ("GET", "/api/extensions/traces/export"),
    ("GET", "/api/extensions/{name}/status"),
    ("GET", "/api/extensions/{name}/v1/{subpath:path}"),
    ("POST", "/api/extensions/{name}/control/intent"),
    ("POST", "/api/extensions/{name}/control/confirm"),
    # /api/telemetry
    ("GET", "/api/telemetry"),
    # /api/tools
    ("GET", "/api/tools/deferred"),
    ("PUT", "/api/tools/deferred"),
    ("GET", "/api/tools/recent"),
    # /api/usage
    ("GET", "/api/usage"),
    # /api/wiki
    ("GET", "/api/wiki/page"),
    ("GET", "/api/wiki/pages"),
    ("GET", "/api/wiki/search"),
    ("GET", "/api/wiki/stats"),
    # /api/sessions checkpoint unified diff
    ("GET", "/api/sessions/{session_id}/checkpoints/{checkpoint_id}/unified-diff"),
    # /api/handoffs (owner-only outside-agent handoffs & per-project egress policy)
    ("GET", "/api/handoffs/agents"),
    ("GET", "/api/handoffs"),
    ("POST", "/api/handoffs"),
    ("GET", "/api/handoffs/{handoff_id}"),
    ("POST", "/api/handoffs/{handoff_id}/send"),
    ("POST", "/api/handoffs/{handoff_id}/cancel"),
    ("GET", "/api/handoffs/egress/{project_id}"),
    ("PUT", "/api/handoffs/egress/{project_id}"),
    # /api/blackboard (blackboard/0 §8: refused to scoped phones; D22 pillars get BLACKBOARD_PILLAR_ALLOWED only)
    ("GET", "/api/blackboard/board"),
    ("POST", "/api/blackboard/run"),
    ("POST", "/api/blackboard/merge"),
    ("POST", "/api/blackboard/interpretations"),
    ("POST", "/api/blackboard/escalate"),
    ("POST", "/api/blackboard/missions"),
    ("POST", "/api/blackboard/missions/{mission_id}/amend"),
    ("GET", "/api/blackboard/pillars"),
    ("POST", "/api/blackboard/pillars"),
    ("POST", "/api/blackboard/pillars/start"),
    ("POST", "/api/blackboard/pillars/stop"),
    ("DELETE", "/api/blackboard/pillars/{pillar_id}"),
    # /api/bots (WP-X.48: owner-only Bots roster, CRUD, manual run & per-bot grant revocation)
    ("GET", "/api/bots"),
    ("POST", "/api/bots"),
    ("POST", "/api/bots/reload"),
    ("GET", "/api/bots/{bot_id}"),
    ("PUT", "/api/bots/{bot_id}"),
    ("DELETE", "/api/bots/{bot_id}"),
    ("POST", "/api/bots/{bot_id}/enable"),
    ("POST", "/api/bots/{bot_id}/disable"),
    ("POST", "/api/bots/{bot_id}/run"),
    ("DELETE", "/api/bots/{bot_id}/grants"),
    ("PUT", "/api/bots/{bot_id}/grants/{grant_id}/run-mode"),
    ("GET", "/api/bots/{bot_id}/files"),
    ("GET", "/api/bots/{bot_id}/files/read"),
    ("GET", "/api/bots/{bot_id}/browser-session"),
    ("POST", "/api/bots/{bot_id}/browser-session/sign-in"),
    ("DELETE", "/api/bots/{bot_id}/browser-session"),
    ("GET", "/api/bots/{bot_id}/triggers"),
})

#: D22 limited scope for a Blackboard coordination pillar credential (``platform == "pillar:blackboard"``).
#: Default-deny everywhere else: can never approve anything, pair devices, touch config,
#: amend roadmaps, call ``/api/code`` or ``/api/handoffs``, or open WebSocket / ACP.
BLACKBOARD_PILLAR_ALLOWED: frozenset[tuple[str, str]] = frozenset({
    ("GET", "/api/blackboard/board"),
    ("POST", "/api/blackboard/run"),
    ("POST", "/api/blackboard/merge"),
    ("POST", "/api/blackboard/interpretations"),
    ("POST", "/api/blackboard/escalate"),
})


def is_blackboard_pillar_allowed(method: str, path: str) -> bool:
    """May a ``pillar:blackboard`` credential call *method* *path*? (D22 default-deny)."""
    return _listed(BLACKBOARD_PILLAR_ALLOWED, method, path)


def _listed(table: frozenset[tuple[str, str]], method: str, path: str) -> bool:
    verb = (method or "").upper()
    if verb == "HEAD":
        verb = "GET"
    if len(path) > 1 and path.endswith("/") and not path.endswith("//"):
        path = path[:-1]
    return any(m == verb and _matches(pattern, path) for m, pattern in table)


_OPERATOR_ONLY_LITERALS: frozenset[tuple[str, str]] = frozenset(
    (m, p) for m, p in OPERATOR_ONLY if "{" not in p)


def is_upload_only_allowed(method: str, path: str) -> bool:
    """May an upload-only device call *method* *path* (the ROUTED path)? Only :data:`UPLOAD_ONLY_ALLOWED`."""
    return _listed(UPLOAD_ONLY_ALLOWED, method, path)


def is_studio_only_allowed(method: str, path: str) -> bool:
    """May a studio-only device call *method* *path* (the ROUTED path)? Only :data:`STUDIO_ONLY_ALLOWED`."""
    return _listed(STUDIO_ONLY_ALLOWED, method, path)


def is_scoped_allowed(method: str, path: str, *, marked: Callable[[], bool] | None = None) -> bool:
    """May a scoped device call *method* *path*? *path* is the ROUTED path (``scope["path"]``), never the URL.

    *marked* answers "has an operator marked THIS device for computer use?"; it is called only for a route in
    :data:`MARKED_DEVICE_ALLOWED`, so the common request never touches the registry for it. A failing answer is no.
    """
    # A route NAMED operator-only wins over a placeholder pattern that also matches its path: ``{request_id}`` is
    # any one segment, so ``GET /api/approvals/{request_id}`` also matches ``GET /api/approvals/grants``, and the
    # handler that runs is not what decides this. Only literal paths are checked here (a pattern in both tables is
    # the classification test's to refuse).
    if _listed(_OPERATOR_ONLY_LITERALS, method, path):
        return False
    if _listed(SCOPED_ALLOWED, method, path):
        return True
    if marked is not None and _listed(MARKED_DEVICE_ALLOWED, method, path):
        try:
            return bool(marked())
        except Exception:                                  # noqa: BLE001 - fail closed on any doubt
            return False
    return False


#: Prefixes NEVER permitted via ``web.cors.allow_loopback_ports`` on REST (defense-in-depth alongside
#: default-deny against :data:`LOOPBACK_CORS_ALLOWED`).
_LOOPBACK_EXCLUDED_PREFIXES: tuple[str, ...] = ("/acp", "/api/approvals")

#: Upload paths NEVER permitted via ``web.cors.allow_loopback_ports`` (in addition to default-deny).
_LOOPBACK_EXCLUDED_UPLOAD_PATHS: frozenset[str] = frozenset({
    "/api/learning/live-upload",
    "/api/learning/video-ingest/upload",
    "/api/chat/upload",
    "/api/files/upload",
    "/api/uploads",
})


def _normalise_route_path(path: str) -> str:
    norm = _re.sub(r"/{2,}", "/", path or "")
    if len(norm) > 1 and norm.endswith("/"):
        norm = norm[:-1]
    return norm


def is_loopback_cors_excluded_path(path: str) -> bool:
    """Paths NEVER permitted via ``web.cors.allow_loopback_ports``: ``/acp``, approvals, and uploads."""
    norm = _normalise_route_path(path).lower()
    if not norm:
        return True
    for prefix in _LOOPBACK_EXCLUDED_PREFIXES:
        if norm == prefix or norm.startswith(prefix + "/"):
            return True
    if norm in _LOOPBACK_EXCLUDED_UPLOAD_PATHS or norm.endswith(("/upload", "/uploads")):
        return True
    return False


#: Exact subset of :data:`SCOPED_ALLOWED` permitted via ``web.cors.allow_loopback_ports``:
#: excludes approvals, uploads, ``/acp``, ``OPERATOR_ONLY``, ``MARKED_DEVICE_ALLOWED``,
#: ``UPLOAD_ONLY_ALLOWED``, ``STUDIO_ONLY_ALLOWED`` (its token is refused there anyway), ``PUBLIC_ROUTES``,
#: and ``OUTSIDE_THE_GATE``.
LOOPBACK_CORS_ALLOWED: frozenset[tuple[str, str]] = frozenset(
    (m, p) for m, p in SCOPED_ALLOWED if not is_loopback_cors_excluded_path(p)
)


def loopback_cors_allowed_methods(path: str, *, requested_method: str | None = None) -> tuple[str, ...]:
    """Sorted HTTP methods permitted for *path* under :data:`LOOPBACK_CORS_ALLOWED` (empty if disallowed).

    Includes ``HEAD`` only when ``GET`` is allowed on *path* AND *requested_method* is ``HEAD``.
    """
    if not isinstance(path, str) or not path or is_loopback_cors_excluded_path(path):
        return ()
    clean = path[:-1] if len(path) > 1 and path.endswith("/") and not path.endswith("//") else path
    methods = {
        m for m, pattern in LOOPBACK_CORS_ALLOWED
        if _matches(pattern, clean) and not _listed(_OPERATOR_ONLY_LITERALS, m, path)
    }
    if (requested_method or "").strip().upper() == "HEAD" and "GET" in methods:
        methods.add("HEAD")
    return tuple(sorted(methods))


def is_loopback_cors_allowed(method: str | None, path: str) -> bool:
    """May a request admitted ONLY via ``web.cors.allow_loopback_ports`` reach *method* *path*?

    Default-deny: only :data:`LOOPBACK_CORS_ALLOWED` (``SCOPED_ALLOWED`` minus approvals).
    ``/acp``, approvals, uploads, ``OPERATOR_ONLY``, ``MARKED_DEVICE_ALLOWED``, ``PUBLIC_ROUTES``,
    and any non-scoped route are always refused.
    """
    if not isinstance(path, str) or not path or is_loopback_cors_excluded_path(path):
        return False
    if method is not None:
        if _listed(_OPERATOR_ONLY_LITERALS, method, path):
            return False
        return _listed(LOOPBACK_CORS_ALLOWED, method, path)
    # Path-only query (e.g. CorsPolicy.allows(origin, path) without method):
    # allow only when at least one LOOPBACK_CORS_ALLOWED route matches this path
    # without being overridden by an operator-only literal for that method.
    clean = path[:-1] if len(path) > 1 and path.endswith("/") and not path.endswith("//") else path
    return any(
        _matches(pattern, clean) and not _listed(_OPERATOR_ONLY_LITERALS, m, path)
        for m, pattern in LOOPBACK_CORS_ALLOWED
    )
