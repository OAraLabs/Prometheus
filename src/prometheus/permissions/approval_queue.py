"""Approval queue — Telegram-based confirmation flow for LEVEL 1 actions.

When SecurityGate returns requires_confirmation=True, the queue sends a
Telegram message asking the user to approve or deny.  The agent waits
for the response (with timeout).
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4

from prometheus.engine.tool_context import RUN_SESSION
from prometheus.permissions import approver as _approver
from prometheus.permissions.approver import Approver
from prometheus.permissions.argument_view import (
    MAX_ARGUMENTS,
    format_arguments,
    render_arguments,
    view_was_cut,
)
from prometheus.permissions.critical import is_critical

logger = logging.getLogger(__name__)


#: The one shape of a request id, minted by :func:`new_request_id` for every queue (the approval queue, the
#: computer-use channel, hold lifts). The REST approve and deny routes take nothing else (web/server.py).
_REQUEST_ID = re.compile(r"[0-9a-f]{8}")


def new_request_id() -> str:
    """A fresh request id: 8 lowercase hex characters."""
    return uuid4().hex[:8]


def is_request_id(value: Any) -> bool:
    """Is *value* a request id as :func:`new_request_id` makes them? Not ``all``, not a scope word, nothing else."""
    return isinstance(value, str) and _REQUEST_ID.fullmatch(value) is not None


#: SPRINT-CONSENT Phase 4. Was 300 (5 minutes), and the field incident is the
#: argument: a request raised at 15:52 was popped at 15:57 EXACTLY, and the
#: operator's `/approve always` arrived after the window had closed. It read
#: as a broken feature and cost hours to diagnose as an expiry.
#:
#: 5 minutes is shorter than a human's response latency to a phone
#: notification — it assumes the operator is already looking at the chat.
#: 30 minutes is chosen because it spans a meeting, a commute or a meal, and
#: the cost of the longer window is bounded: a pending request holds ONE tool
#: call open, it is visible the whole time in `/pending` and `/api/approvals`,
#: and the loop's own iteration cap still ends the turn. An unanswered
#: request now expires with a NOTIFICATION rather than silence, so a long
#: window can no longer be mistaken for a lost one.
#:
#: MUST equal the template value (config/prometheus.yaml.default). The config
#: drift guard compares key PRESENCE and cannot see a value divergence — that
#: is exactly how live `max_tool_iterations: 50` sat against a template
#: saying 25.
DEFAULT_APPROVAL_TIMEOUT_SECONDS = 1800


class ApprovalResult(str, Enum):
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"


@dataclass
class PendingAction:
    """A tool call waiting for user approval.

    ``grant_file_path`` / ``grant_command`` carry the STRUCTURED target of the
    pending call (set by SecurityGate.request_approval) so a scoped approval
    (/approve session|always) can derive a Grant without parsing the free-text
    description.
    """

    request_id: str
    tool_name: str
    description: str
    created_at: float = field(default_factory=time.time)
    grant_file_path: str | None = None
    grant_command: str | None = None
    #: The computer-use extent, when this is a desktop action. Third member of
    #: the structured-target family above; see permissions/computer_extent.py.
    grant_computer_action: "Any | None" = None
    #: Exact single target id for a per-target tool grant (``kind="tool_target"``), read from the call's own
    #: arguments (checker.tool_target_to_remember), and the digest of its other arguments the grant is held to.
    grant_tool_target: str | None = None
    grant_tool_args_digest: str = ""
    #: The structured approval card Prometheus built for an Extension's MCP call (checker.build_approval_card;
    #: the extension's own text inside it is marked untrusted). Owner only: scoped callers never see it.
    card: "dict[str, Any] | None" = None
    #: THE ARGUMENTS BEING APPROVED, redacted and truncated at the point of
    #: capture. Not decoration: for `type_text` the arguments ARE the decision,
    #: and approving a keystroke without seeing it is not consent. Kept as a
    #: mapping rather than pre-rendered text so each surface (Telegram prose,
    #: Beacon's card) formats it for its own width.
    arguments: "dict[str, Any] | None" = None
    #: A desktop task's prompt (computer-use v1.1, the door): which task and
    #: which chat session asked. None for a request raised outside any task.
    task_id: str | None = None
    #: The conversation that raised this request: a desktop prompt names it, and
    #: every other request is stamped at creation with the run in progress
    #: (``engine.tool_context.RUN_SESSION``), None outside a run. It is NOT on the
    #: wire (``serialize_pending`` still adds it only for a desktop prompt): it is
    #: how a scoped device is shown, and may answer, only its own sessions' calls.
    session_id: str | None = None
    #: Bot id captured at request creation time (WP-X.48 / B-1) so async approval
    #: handlers (Telegram/REST/Beacon tasks where ``RUN_BOT_ID`` is ``None``) still
    #: stamp the exact bot scope on any derived grant and never widen to owner scope.
    bot_id: str | None = None
    #: APPROVE-ONCE ONLY. A door prompt never offers a lasting scope: one
    #: "always" on "Click the push button 'Send'" would mint a grant for every
    #: session, surface and origin, and outlive the binding (W2). The binding
    #: is the lasting consent; ``prospective_extents`` offers nothing and the
    #: channel refuses any scope but once.
    once_only: bool = False
    #: Non-grantable always-ask floor (money-moving, outbound calls, or owner-listed
    #: ``security.always_ask_tools``): always approve-once and critical.
    always_ask: bool = False
    #: True when raised by a suspended unattended bot routine (`approval_mode: ask`):
    #: always approve-once (never silently mints standing grants).
    unattended: bool = False
    #: The length of the text a desktop action would type, counted from the
    #: RAW text. What a stored or backfilled copy carries instead of the text
    #: itself (computer-use v1.1 §5.2.2).
    text_chars: int | None = None
    #: A spawned WORKER's request (PR-6, #704): which worker asked. It is filed
    #: under the worker's parent conversation (``session_id``) and is
    #: approve-once only — the worker's gate is not this one, so a lasting
    #: grant here would grant nothing. Not ``task_id``: that means a DESKTOP
    #: prompt, with the desktop's own approval rules.
    worker_task_id: str | None = None
    #: A request to LIFT A DEVICE'S HOLD (permissions/hold_lifts.py): which device. Approve-once, answered only
    #: by a person, never by "approve all"; the hold stands until then.
    hold_device_id: str | None = None
    #: The arguments were cut or masked when captured (``argument_view.view_was_cut``): what a surface shows
    #: is not the whole call, so it is answered in the app (``permissions/critical.py``).
    arguments_cut: bool = False
    #: Something a person would want to see was NOT sent (``argument_view.RenderedArguments.left_out``: an argument named
    #: ``_x`` left out, a value cut, an overflow, a worker's unsent arguments; a mask alone is not). This is the wire's
    #: ``arguments_cut`` (``serialize_pending``); the field above is the broader "answer it in the app" reason.
    arguments_left_out: bool = False
    #: What the owner's critical lists matched at capture, from the RAW arguments (``CriticalRules.matches``).
    critical_matches: tuple[str, ...] = ()
    #: The chat the prompt went to (Telegram), so a withdrawal is told where the request was asked. None: no chat.
    notify_chat: Any = None
    _event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    _result: ApprovalResult = ApprovalResult.TIMEOUT


SCOPE_ONCE = "once"

#: Scopes that create a remembered grant. Order is the order the prompt
#: offers them: narrowest duration first.
GRANT_SCOPES: tuple[str, ...] = ("until-restart", "always")

#: Suffix opting in to the directory-widening (was the silent default pre-#232).
WIDEN_SUFFIX = "here"

#: Retired spellings kept working so muscle memory does not break. "session"
#: is the pre-#232 name; it never meant a session (one gate per process,
#: _grants never cleared) which is why it is an alias and not an offer.
_SCOPE_ALIASES: dict[str, str] = {
    "session": "until-restart",
    "until_restart": "until-restart",
    "session here": "until-restart here",
    "until_restart here": "until-restart here",
}


def approve_verbs() -> tuple[str, ...]:
    """Every scope verb the system accepts, canonical spellings only."""
    return (SCOPE_ONCE, *GRANT_SCOPES,
            *(f"{g} {WIDEN_SUFFIX}" for g in GRANT_SCOPES))


def normalise_scope(raw: str | None) -> str | None:
    """Canonical scope verb, or None if it is not one.

    THE single source of truth. Callers must treat None as "reject" — never
    as a default, which is how the widest grant in the system used to be
    produced from the least information.
    """
    s = " ".join((raw or "").split()).lower()
    if not s:
        return SCOPE_ONCE
    s = _SCOPE_ALIASES.get(s, s)
    return s if s in approve_verbs() else None


def scope_is_persistent(scope: str) -> bool:
    """Does this verb create a grant that outlives the process?"""
    return scope.split()[0] == "always"


def scope_widens(scope: str) -> bool:
    """Does this verb opt in to the directory grant?"""
    return scope.endswith(f" {WIDEN_SUFFIX}")


#: How a wire verb is STORED on the Grant record. These are a different
#: vocabulary from the verbs, not a different spelling of them: the operator
#: types ``always``, the record carries ``persistent``. Named so the two
#: literals stop being retyped at each site that needs them.
SCOPE_STORED_PERSISTENT = "persistent"
SCOPE_STORED_UNTIL_RESTART = "until_restart"


def stored_scope_for(verb: str) -> str:
    """The stored scope for a wire verb. ONE converter, not a literal per site.

    This expression was hand-written at two call sites, and the divergence was
    not hypothetical: ``prospective_extents`` applied it before describing and
    the approval path did not apply it before auditing, so the prompt was right
    and the audit row was wrong.
    """
    return (SCOPE_STORED_PERSISTENT if scope_is_persistent(verb)
            else SCOPE_STORED_UNTIL_RESTART)


def derive_grant(
    action: PendingAction, root: str | None = None, *,
    verb: str = SCOPE_ONCE,
    granted_by: dict[str, str] | None = None,
):
    """Build the Grant a scoped approval would remember, or None.

    - ``root`` given: grant writes under that path (file tools only).
    - else a file target: grant EXACTLY that file by default; a widening
      verb (``… here``) grants its parent directory instead.

    ``verb`` is the canonical wire verb. It sets BOTH ``widened`` and
    ``scope`` on the record. Neither is a caller's responsibility: leaving
    ``scope`` to callers meant one patched it and one did not, and the one
    that did not was the audit trail.
    - else a command target: grant that exact command (single invocation).
    - else: **None** — extent is unknown, so no grant can be described and
      none is created. See the rule-4 comment below.

    Returns ``Grant | None``. Callers MUST handle None: it means "approve
    once, remember nothing", not "grant everything".
    """
    from pathlib import Path as _Path

    from prometheus.engine.tool_context import is_unattended_run
    from prometheus.memory.session_kind import BOT_ID_PATTERN, bot_id_from_session, is_bot_session
    from prometheus.permissions.checker import (
        GRANT_RUN_MODE_ATTENDED,
        Grant,
        is_single_invocation,
    )
    from prometheus.permissions.computer_extent import COMPUTER_ACTION_KIND

    if action.once_only or is_unattended_run():
        return None
    session_bot: str | None = None
    if is_bot_session(action.session_id):
        session_bot = bot_id_from_session(action.session_id)
        if session_bot is None:
            # Fail closed: never mint an unscoped owner grant for a malformed bot: session id.
            return None
    action_bot: str | None = None
    if action.bot_id is not None:
        if not isinstance(action.bot_id, str) or not BOT_ID_PATTERN.fullmatch(action.bot_id.strip()):
            return None
        action_bot = action.bot_id.strip()
    if action_bot is not None and session_bot is not None and action_bot != session_bot:
        # Fail closed on conflicting bot identity.
        return None
    if action_bot is not None and action.session_id is not None and session_bot is None:
        # Fail closed: bot_id set on a non-bot session must never mint a grant.
        return None
    grant_bot_id = action_bot or session_bot

    extent = action.grant_computer_action
    if extent is not None:
        # NOT REMEMBERABLE WHEN THE CALL CARRIES A PAYLOAD, and this is the
        # whole reason the check lives here rather than at the prompt: the
        # prompt renders from prospective_extents(), which renders from THIS
        # function, so a payload-bearing action offers no lasting scope on any
        # surface without a second place to keep in step.
        #
        # `firefox:type_text:background` would mean "type ANY text into
        # Firefox, forever" — minted from a prompt that showed one string.
        # That is the narrow-prompt/wide-grant inversion rule 4 below exists
        # to refuse, arriving from a new direction. The extent has no term for
        # the payload and one cannot be added: the only stable handles Cua
        # offers are snapshot-bound element tokens, which die on the next
        # observation. So the honest answer is the same one: approve once.
        if not extent.rememberable:
            return None
        if root:
            # A directory root is meaningless for a desktop action. Returning
            # the path grant instead would silently answer a different
            # question, so refuse rather than guess.
            return None
        return Grant(
            kind=COMPUTER_ACTION_KIND,
            value=extent.value,
            tool_name=action.tool_name,
            request_id=action.request_id,
            granted_by=granted_by,
            # An app:verb:delivery extent covers exactly itself. There is no
            # wider version of it to opt into, so `… here` cannot widen it.
            widened=False,
            scope=stored_scope_for(verb),
            bot_id=grant_bot_id,
            run_mode=GRANT_RUN_MODE_ATTENDED,
        )

    if action.grant_tool_target:
        # Never for a critical request (the owner's lists, or anything else permissions/critical.py names), never
        # widened, and only with the other arguments the owner saw.
        if root or scope_widens(verb) or is_critical(action) or not action.grant_tool_args_digest:
            return None
        from prometheus.permissions.checker import TOOL_TARGET_KIND
        return Grant(
            kind=TOOL_TARGET_KIND,
            value=action.grant_tool_target,
            args_digest=action.grant_tool_args_digest,
            tool_name=action.tool_name,
            request_id=action.request_id,
            granted_by=granted_by,
            widened=False,
            scope=stored_scope_for(verb),
            bot_id=grant_bot_id,
            run_mode=GRANT_RUN_MODE_ATTENDED,
        )

    if root:
        return Grant(
            kind="path_prefix",
            value=str(_Path(root).expanduser().resolve()),
            tool_name=action.tool_name,
            request_id=action.request_id,
            granted_by=granted_by,
            # A root IS a subtree by construction — that is what a root means.
            widened=True,
            scope=stored_scope_for(verb),
            bot_id=grant_bot_id,
            run_mode=GRANT_RUN_MODE_ATTENDED,
        )
    if action.grant_file_path:
        # ⚠ resolve() RAISES on a symlink loop (RuntimeError) and can raise
        # OSError on a broken or unresponsive mount. That raise pre-dates this
        # sprint — but derive_grant used to run only AFTER the operator
        # answered, so it broke an approval; it now also runs at PROMPT time,
        # where an uncaught raise means the prompt is never sent and the
        # operator never learns a permission was requested. Failing closed to
        # the unresolved literal keeps the request visible; the grant is then
        # narrower than a resolved one, never wider, so the failure direction
        # is safe.
        try:
            target = _Path(action.grant_file_path).expanduser().resolve()
        except (OSError, RuntimeError):
            target = _Path(action.grant_file_path).expanduser()
        # SPRINT-CONSENT Phase 1 — THE DEFAULT NARROWS. This returned
        # ``target.parent`` unconditionally, so approving ONE file in $HOME
        # granted write_file across ALL of $HOME, permanently, while the
        # prompt showed only the one path. The directory semantic is
        # deliberate and useful; it is not defensible as a SILENT default.
        # It is now opt-in (``/approve always here``).
        widen = scope_widens(verb)
        value = str(target.parent) if widen else str(target)
        return Grant(
            kind="path_prefix",
            value=value,
            tool_name=action.tool_name,
            request_id=action.request_id,
            granted_by=granted_by,
            # The one place that KNOWS. describe() used to rediscover this
            # with a stat and got it wrong whenever the directory did not
            # exist yet — which, for a widening approval, is the usual case,
            # because the directory is created by the very action being
            # approved. Recorded here, read there, never re-derived.
            widened=bool(widen),
            scope=stored_scope_for(verb),
            bot_id=grant_bot_id,
            run_mode=GRANT_RUN_MODE_ATTENDED,
        )
    if action.grant_command and is_single_invocation(action.grant_command):
        # A chained or substituting command is not offered: Grant.matches refuses it, so "always" would promise a
        # remembered approval that never applies and write a dead row to the config. It falls through to rule 4:
        # approve once, remember nothing, and say so.
        return Grant(
            kind="command_prefix",
            value=action.grant_command,
            tool_name="bash",
            request_id=action.request_id,
            granted_by=granted_by,
            scope=stored_scope_for(verb),
            bot_id=grant_bot_id,
            run_mode=GRANT_RUN_MODE_ATTENDED,
        )
    # SPRINT-CONSENT Phase 1 — RULE 4 PRODUCES NO GRANT.
    #
    # This used to return ``Grant(kind="tool", value="")`` — a grant whose
    # matches() never looks at a path, i.e. the WIDEST grant in the system,
    # produced by the case carrying the LEAST information (a strict-mode
    # prompt whose reason names no target). That inversion should not exist.
    #
    # If extent cannot be determined it cannot be described, and consent that
    # cannot be described cannot be informed. The caller approves ONCE and
    # says why nothing was remembered.
    return None


# ---------------------------------------------------------------------------
# THE APPROVE-SCOPE VOCABULARY — one definition, every surface derives from it
# ---------------------------------------------------------------------------
#
# ⚠ THIS EXISTS BECAUSE THE VOCABULARY DRIFTED THE DAY IT WAS INTRODUCED.
# #232 added "until-restart" and "always here" to the chat parser and to the
# prompt, and left `server.py`'s validator asserting the OLD three verbs. The
# REST surface then 400'd the exact verbs the prompt was offering, so Beacon
# could not opt into the directory grant at all. Found by a live outcome
# check, not by any test — the gateway-parity guard covers command
# REGISTRATION, not payload VOCABULARY, so it looked like it protected surface
# parity and protected a subset of it.
#
# A guard asserting "these two lists match" was the obvious fix and is the
# worse one: it keeps two lists and adds a third thing to maintain. A default
# beats a check (Standing-Principles §13). There is now ONE definition, and
# the parser, the REST validator and the prompt all derive from it, so they
# cannot disagree — there is no second list to drift.



def prospective_extents(action: PendingAction) -> dict[str, str]:
    """What each scope verb WOULD grant, described in operator terms.

    SPRINT-CONSENT Phase 1 / 0e — THE ONE COMPUTED EXTENT.

    The prompt used to state duration ("remember permanently") and never
    extent, while ``derive_grant`` quietly widened a single file to its whole
    parent directory. The operator learned the true scope only afterwards, in
    the response, by which time the grant existed and could not be revoked.
    That is consent obtained under a false description.

    Both surfaces render from THIS function — Telegram formats it into prose,
    Beacon ships it as a field in ``/api/approvals``. Neither re-derives it,
    and it calls the same ``derive_grant`` the approval path will call, so the
    description and the grant cannot drift (Standing-Principles §17).

    Keys are the scope verbs; a verb is ABSENT when it would create no grant.
    """
    out: dict[str, str] = {}
    if getattr(action, "once_only", False):
        return out  # a door prompt offers no lasting scope (W2)
    if derive_grant(action) is None:
        return out
    # Derived from GRANT_SCOPES, never hand-listed — a verb added there is
    # offered here, accepted by the parser, and accepted by REST, with no
    # second list to update.
    for verb in approve_verbs():
        if verb == SCOPE_ONCE:
            continue
        if scope_widens(verb) and not action.grant_file_path:
            continue  # nothing to widen for a command-scoped request
        g = derive_grant(action, verb=verb)
        if g is None:
            continue
        out[verb] = g.describe()
    return out


def _humanise_window(seconds) -> str:
    """'30 min' / '45 s'. Never '0.0 min'.

    ``self._timeout // 60`` renders 0.0 for any sub-minute window — which a
    test with a short timeout surfaced, and which an operator with a 30-second
    window would have read as "expires immediately".
    """
    seconds = float(seconds or 0)
    if seconds >= 60:
        return f"{int(seconds // 60)} min"
    return f"{int(seconds)} s"


class ApprovalQueue:
    """Manages pending LEVEL 1 approval requests via Telegram.

    Usage -- BOTH hops, in this order::

        gate = SecurityGate(...)                      # the gate exists first
        queue = ApprovalQueue(security_gate=gate, telegram_adapter=tg)
        gate._approval_queue = queue                  # the late-bound hop

        # In agent loop, when requires_confirmation:
        result = await queue.request_approval("bash", "git push origin main")
        if result == ApprovalResult.APPROVED:
            # execute

    THIS EXAMPLE USED TO SHOW ONLY ``SecurityGate(..., approval_queue=queue)``
    under the heading "Wire into SecurityGate" -- which is the gate -> queue
    hop. The queue -> gate hop is the one that records grants and writes every
    resolution row to the audit log, and it appeared in no example, in no
    docstring, and on exactly one line of the daemon. A reader following this
    block built a queue that reported "Approved" and stored nothing. It is a
    constructor argument now, so that queue can no longer be built.
    """

    #: True on a channel that exists for prompts of its OWN kind (desktop tasks, hold lifts) and answers them only
    #: through a person check. ``worker_queue`` prefers a queue where this is False.
    own_prompts_only = False

    def __init__(
        self,
        *,
        security_gate: Any,
        telegram_adapter=None,
        timeout_seconds: int = DEFAULT_APPROVAL_TIMEOUT_SECONDS,
        default_chat_id: int | None = None,
    ) -> None:
        # REQUIRED, AND THE DIRECTION IS THE WHOLE POINT. The gate and the
        # queue reference each other at RUNTIME, so one of the two hops has
        # to be late-bound -- but they fail in OPPOSITE directions, and this
        # class used to late-bind both:
        #
        #   gate._approval_queue missing -> request_approval returns False
        #                                   -> the action is DENIED. Safe.
        #   queue._security_gate missing -> "Approved", nothing stored, and
        #                                   no audit row at all. Unsafe.
        #
        # So the failing-OPEN direction is the constructor argument, and the
        # failing-closed one stays late-bound (daemon.py, once the queue
        # exists). Keyword-only on purpose: every call site already passes
        # keywords, and a positional first parameter would silently accept
        # ApprovalQueue(tg), with a telegram adapter sitting in the gate slot.
        if security_gate is None:
            raise ValueError(
                "ApprovalQueue requires a SecurityGate. It was attached "
                "after construction for as long as this class existed, and "
                "exactly ONE site on any surface ever did it -- so any other "
                "queue answered an always-scope approval with 'Approved', "
                "stored nothing, and wrote no resolution row to the audit "
                "log. Pass the gate; the class docstring shows both hops."
            )
        self._security_gate = security_gate
        self._telegram = telegram_adapter
        self._timeout = timeout_seconds
        self._default_chat_id = default_chat_id
        self.pending: dict[str, PendingAction] = {}
        # Where each request came from, kept after the request leaves ``pending`` so a resolution frame is
        # routed exactly like the request's: request id -> (session id or None, is a desktop prompt).
        self._origins: OrderedDict[str, tuple[str | None, bool]] = OrderedDict()
        # How each request ENDED, kept after it leaves ``pending`` (as ``_origins``), so a late answer is told why it
        # acts on nothing: request id -> (resolution, detail): approved / denied / expired / withdrawn (+ the reason).
        self._finished: OrderedDict[str, tuple[str, str]] = OrderedDict()
        # Late-wired SignalBus (daemon.py sets it after the bus exists, same
        # pattern as extractor/skill_creator). While None, emission silently
        # skips — behavior identical to pre-push-approval builds.
        self.signal_bus = None

    #: How many requests' origins are remembered. A request lives minutes; this is a ring, not an archive.
    ORIGINS_REMEMBERED = 512

    def _register(self, action: PendingAction) -> None:
        """Make *action* pending, and remember where it came from.

        The one place a request becomes pending (the desktop channel, a subclass, uses it too), so the origin
        log cannot miss one. Who may SEE a request (a scoped device sees its own sessions', over REST and over
        the WebSocket) is decided from this: ``origin_of``.
        """
        self.pending[action.request_id] = action
        self._origins[action.request_id] = (action.session_id, action.task_id is not None)
        self._origins.move_to_end(action.request_id)
        while len(self._origins) > self.ORIGINS_REMEMBERED:
            self._origins.popitem(last=False)

    def _remember_end(self, request_id: str, resolution: str, detail: str = "") -> None:
        self._finished[request_id] = (resolution, detail)
        self._finished.move_to_end(request_id)
        while len(self._finished) > self.ORIGINS_REMEMBERED:
            self._finished.popitem(last=False)

    def _critical_rules(self) -> Any:
        """The owner's critical lists (``push.critical_*``); the launcher sets them, the defaults otherwise.

        When a bot run is active with ``extra_critical`` (``RUN_EXTRA_CRITICAL``), those rules are merged
        additively onto the daemon's base rules — a bot manifest may add critical actions, never remove them.
        """
        rules = getattr(self, "critical_rules", None)
        if rules is None:
            from prometheus.permissions.critical import CriticalRules

            rules = CriticalRules()
        from prometheus.engine.tool_context import RUN_EXTRA_CRITICAL

        extra = RUN_EXTRA_CRITICAL.get()
        if extra is not None and hasattr(rules, "merge_additive"):
            return rules.merge_additive(extra)
        return rules

    def finished(self, request_id: str) -> tuple[str, str] | None:
        """``(resolution, detail)`` for a request this queue raised and that has ended (``approved``, ``denied``,
        ``expired`` or ``withdrawn`` with its reason), or None if it is still pending, never existed here, or is
        older than the log. A restart forgets everything: the queue lives in memory."""
        return self._finished.get(request_id)

    def origin_of(self, request_id: str) -> tuple[str | None, bool] | None:
        """``(session id, is a desktop prompt)`` for a request this queue raised, or None if it never did
        (or it is older than the log). Outlives the pending entry."""
        return self._origins.get(request_id)

    def serialize_pending(self, action: PendingAction, *, include_card: bool = True) -> dict:
        """The canonical wire shape of one pending request.

        THE one serializer. THREE consumers take this dict — they cannot
        drift, the same property SPRINT-CONSENT enforced for grant extents,
        and any new consumer takes this rather than re-deriving:

          1. ``GET /api/approvals`` (server.py) — pull, bearer-gated.
          2. the ``approval_pending`` WS signal — push to connected clients.
          3. ⚠ **APNs**, via ``push.PushDispatcher.on_signal``, which the
             launcher subscribes to ``"*"`` on the SignalBus when
             ``push.enabled``. It fans out to EVERY registered device,
             unconditionally and off-box.

        ⚠ (3) IS NOT LIKE (1) AND (2), and this docstring said "two
        transports" until 2026-09-19, which undercounted exactly the consumer
        whose reach is widest. The first two are answered to someone already
        holding a token or a socket; the third is unsolicited delivery to
        every phone that ever registered, through Apple. Two consequences a
        reader needs before touching either end:

          * ``_push_approval`` builds its OWN body and today takes only
            ``tool_name``, the first line of ``description``, ``request_id``,
            ``expires_at``, ``critical`` and a bot's ``bot_id`` from here (a
            desktop task's and a memory change's: only ``request_id`` and
            ``expires_at``) — so ``arguments`` do NOT reach APNs. Adding a
            field to THAT body ships it through Apple to every owner device.
            ``test_approval_push_body_stays_narrow`` fails the build if the
            set changes, so the decision is deliberate rather than noticed
            later.
          * "ephemeral, never persisted" is therefore NOT a property the
            daemon can promise on its own about anything in this dict.

        PROVENANCE: ``extents`` is the COMPUTED extent of each scope verb —
        the same dict Telegram formats into prose, from ``prospective_extents``
        (which calls the same ``derive_grant`` the approval path will call),
        so the description an operator consents to and the grant they get
        cannot drift (Standing-Principles §17). An empty ``extents`` is
        meaningful, not missing: no describable target, no remembered grant
        on offer, the UI must not present one. ``expires_at`` comes from the
        QUEUE's timeout (``self.expires_at``), not the module constant — the
        constant is the default; the instance is what actually counts down.
        """
        return {
            "request_id": action.request_id,
            "tool_name": action.tool_name,
            "description": action.description,
            "created_at": action.created_at,
            "expires_at": self.expires_at(action),
            "extents": prospective_extents(action),
            # Answer in the app, never from a notification (permissions/critical.py). Computed HERE, once, so the
            # REST list, the approval_pending frame and the push cannot disagree.
            "critical": is_critical(action),
            # Already redacted and truncated (see PendingAction.arguments).
            # None means "this call had no arguments worth showing", which is
            # different from {} and Beacon may render the difference.
            "arguments": action.arguments,
            # ONLY when something a person would want to see was not sent (a key left out, a value cut, an overflow, a
            # worker's unsent arguments), and absent otherwise, never false: a client that does not know the field
            # reads nothing, and a call with nothing left out is as before. A mask alone is not one (the value is
            # there, and says ``***``).
            **({"arguments_cut": True} if action.arguments_left_out else {}),
            # A desktop task's prompt says which task and session asked, and
            # that it is approve-once. ABSENT for every other request, so no
            # existing payload changes shape.
            **({"task_id": action.task_id, "session_id": action.session_id,
                "once_only": True, "text_chars": action.text_chars,
                "extent": (action.grant_computer_action.value
                           if action.grant_computer_action is not None
                           else None)}
               if action.task_id is not None else {}),
            # A spawned worker's request: which worker, which conversation,
            # approve once. ABSENT for every other request.
            **({"worker_task_id": action.worker_task_id, "session_id": action.session_id,
                "once_only": True}
               if action.worker_task_id is not None else {}),
            # A Bot run's approval request: labeled with bot_id in NEEDS YOU
            # so the owner always knows which bot asked. ABSENT for non-bot requests.
            **({"bot_id": action.bot_id, "session_id": action.session_id}
               if action.bot_id is not None else {}),
            # Non-grantable always-ask floor (absent when false so ordinary payloads stay byte-identical).
            **({"always_ask": True, "once_only": True} if action.always_ask else {}),
            # Suspended unattended bot approval (absent when false).
            **({"unattended": True, "once_only": True} if action.unattended else {}),
            # Owner-only structured card payload supplied by an Extension.
            **({"card": action.card}
               if include_card and action.card is not None else {}),
        }

    async def _emit(self, kind: str, payload: dict) -> None:
        """Best-effort SignalBus emission — never masks an approval decision.

        A failure here logs at WARNING, not debug: if the bus breaks, push
        silently dies and Beacon falls back to poll — silence that is
        indistinguishable from working, the exact pattern #277 just fixed.
        The try/except stays (an approval must not die because a signal
        failed); the level is what makes the degradation visible.
        """
        bus = getattr(self, "signal_bus", None)
        if bus is None:
            return
        try:
            from prometheus.sentinel.signals import ActivitySignal

            await bus.emit(ActivitySignal(kind=kind, payload=payload, source="approval_queue"))
        except Exception as exc:
            logger.warning("approval signal emission FAILED (%s): %s", kind, exc)

    @property
    def timeout_seconds(self) -> float:
        """The window actually in force on THIS queue, in seconds.

        Public because the alternative is a second surface reading
        ``DEFAULT_APPROVAL_TIMEOUT_SECONDS`` and hoping it matches. It often
        would not: the constant is only the default, while ``self._timeout``
        is what ``asyncio.wait_for`` counts and what the Telegram prose
        renders. A config that sets a different window would leave the
        constant-reading surface confidently wrong.
        """
        return self._timeout

    def expires_at(self, action: PendingAction) -> float:
        """Epoch seconds at which this request's window closes.

        The daemon holds this truth, so the daemon states it. A client that
        computes ``created_at + 1800`` itself is a second surface deriving a
        value the first one already has — the defect class SPRINT-CONSENT
        removed for grant extents (Standing-Principles §17), reintroduced in
        a new place.
        """
        return action.created_at + self._timeout

    #: A worker's time-limit clock: ``task_id -> async context manager`` that stops the clock while it is open (the task
    #: manager's ``waiting_for_approval``, bound by the worker approval route). While a WORKER's request waits for a
    #: person, its clock is stopped, so the wait never counts against its limit. None: nothing to stop.
    worker_clock: Any = None

    def _worker_clock_for(self, action: PendingAction) -> Any:
        if self.worker_clock is None or action.worker_task_id is None:
            return contextlib.nullcontext()
        return self.worker_clock(action.worker_task_id)

    async def request_approval(
        self,
        tool_name: str,
        description: str,
        chat_id: int | None = None,
        grant_file_path: str | None = None,
        grant_command: str | None = None,
        grant_computer_action: Any | None = None,
        grant_tool_target: str | None = None,
        card: dict[str, Any] | None = None,
        arguments: dict[str, Any] | None = None,
        grant_tool_args_digest: str = "",
        *,
        once_only: bool = False,
        always_ask: bool = False,
        is_read_only: bool = False,
        worker_task_id: str | None = None,
        session_id: str | None = None,
    ) -> ApprovalResult:
        """Queue an action for user approval.

        *worker_task_id* / *session_id* / *once_only* file a spawned worker's
        request under the conversation that spawned it, approve-once (see
        ``PendingAction.worker_task_id``). *session_id* defaults to the run in
        progress.

        Sends a Telegram message and waits for /approve or /deny response.
        Returns APPROVED, DENIED, or TIMEOUT.

        ``grant_file_path`` / ``grant_command`` are the structured target of
        the pending call — used to derive a remembered grant when the operator
        answers with /approve session|always.

        RULING ON ``/approve all`` — it keeps an extent line; it is NOT moved
        behind ``/remember``.

        It was the only verb in the prompt whose extent went undescribed,
        because its breadth spans REQUESTS rather than paths. Trimming the
        four described options and leaving the one undescribed option in place
        would have inverted the sprint: the prompt would name only the verb
        whose reach the operator cannot see.

        It does not go behind ``/remember`` because ``/remember`` is defined
        as *options that create a lasting grant* and ``/approve all`` creates
        none — it is once-scoped. Filing a once-scoped verb under a grant menu
        would misdescribe it, which is the same class of error (consent under
        a false description) that this sprint exists to remove.

        So it gets its extent stated in the operator's terms — the COUNT of
        requests it would approve, which is the thing it is actually wide
        over — plus the explicit "creates no lasting grant". And it is shown
        only when ``len(self.pending) > 1``: with a single request pending it
        is identical to ``/approve`` and is pure noise carrying a multi-request
        verb, so it is omitted rather than described.
        """
        from prometheus.engine.tool_context import (
            is_unattended_approval_allowed,
            is_unattended_run,
        )
        from prometheus.permissions.always_ask import is_always_ask

        unattended_ask = is_unattended_approval_allowed()
        if is_unattended_run() and not unattended_ask:
            # Unattended runs (scheduled routines, unattended bot turns) fail closed immediately
            # unless the bot manifest explicitly opted into `approval_mode: ask`.
            logger.info("approval for %s denied fail-closed in unattended run", tool_name)
            return ApprovalResult.DENIED
        if arguments and len(arguments) > MAX_ARGUMENTS:
            # A call with this many arguments cannot be shown to a person, and an agent chooses their names: it is refused,
            # not approved on a view that leaves some out.
            logger.warning("approval for %s refused: %d arguments cannot be shown", tool_name, len(arguments))
            return ApprovalResult.DENIED
        request_id = new_request_id()
        # A desktop action (the gate passes its extent) carries three validated handles on every call: left out of its view.
        rendered = render_arguments(arguments, wire=worker_task_id is not None,
                                    desktop=grant_computer_action is not None)
        view = rendered.view
        from prometheus.engine.tool_context import RUN_BOT_ID
        from prometheus.memory.session_kind import bot_id_from_session, bot_session_id, is_bot_session

        effective_session = session_id or RUN_SESSION.get()
        ambient_bot = RUN_BOT_ID.get()
        captured_bot_id: str | None = None
        gate_patterns = getattr(self._security_gate, "_always_ask_tools", ()) or ()
        effective_always_ask = bool(always_ask) or is_always_ask(
            tool_name,
            is_read_only=bool(is_read_only),
            extra_patterns=gate_patterns,
        )
        effective_once_only = bool(once_only) or effective_always_ask or unattended_ask
        if ambient_bot:
            captured_bot_id = ambient_bot
            if effective_session is None:
                effective_session = bot_session_id(ambient_bot)
            elif bot_id_from_session(effective_session) != ambient_bot:
                # Mismatched session vs RUN_BOT_ID: fail closed to approve-once only.
                effective_once_only = True
        elif is_bot_session(effective_session):
            captured_bot_id = bot_id_from_session(effective_session)
            if captured_bot_id is None:
                effective_once_only = True

        action = PendingAction(
            request_id=request_id,
            tool_name=tool_name,
            description=description,
            grant_file_path=grant_file_path,
            grant_command=grant_command,
            grant_computer_action=grant_computer_action,
            grant_tool_target=grant_tool_target,
            grant_tool_args_digest=grant_tool_args_digest,
            card=card,
            # Redacted and truncated HERE, once, at the point the request is
            # created — so every surface (Telegram, Beacon's card, the audit
            # row) renders the same already-safe mapping and none of them can
            # forget to scrub. Storing the raw dict and scrubbing per surface
            # is how one surface ends up echoing a secret.
            arguments=view,
            # What the view itself says it masked, cut or left out: the ⚠ line or the overflow row (argument_view).
            arguments_cut=view_was_cut(view),
            arguments_left_out=rendered.left_out,
            critical_matches=self._critical_rules().matches(tool_name, arguments, grant_file_path),
            session_id=effective_session,
            bot_id=captured_bot_id,
            once_only=effective_once_only,
            always_ask=effective_always_ask,
            unattended=unattended_ask,
            worker_task_id=worker_task_id,
            notify_chat=chat_id or self._default_chat_id,
        )
        self._register(action)
        # From here the request is listed, so EVERY way out of this call must end it: the signal and the chat notice
        # below are awaits too, and a cancelled asker (a worker whose call dropped or whose process ended) used to
        # leave the entry pending in the window before the wait began: listed, unanswerable, nothing to pop it.
        try:
            await self._emit("approval_pending", self.serialize_pending(action))

            # Send notification via Telegram
            target_chat = chat_id or self._default_chat_id
            if self._telegram and target_chat:
                # The bare forms lead: when this is the only pending request the
                # id is optional, and copying an 8-hex id back is precisely the
                # friction that made operators type `/approve` alone and get
                # usage text instead of an approval.
                # Each scope verb is offered WITH the extent it would grant.
                # "session" is gone: there is one gate per process and _grants is
                # never cleared, so it never meant a session — "until restart" is
                # the true boundary and states it at consent time.
                # PRESENTATION ONLY — ``prospective_extents`` is unchanged and is
                # still the single source of the extents. What moved is WHERE they
                # are rendered.
                #
                # The prompt carried all four verb+extent lines on EVERY request:
                # eleven non-blank lines, four of them repeating the same two
                # paths twice each. Grants are rare and approve-once is common, so
                # the common case was paying the rare case's cost every time.
                #
                # The four lines now live behind ``/remember``, which reproduces
                # them verbatim. ⚠ THE VERB AND ITS EXTENT STAY ON ONE LINE, there
                # and here — that is the property this sprint exists to hold
                # (consent obtained under a false description), and a menu that
                # named the verbs while deferring their extents to a second round
                # trip would reintroduce exactly the defect. The round trip costs
                # a message only when a lasting grant is actually wanted.
                extents = prospective_extents(action)
                lines = [
                    "Permission requested:",
                    f"Tool: {tool_name}",
                    f"Action: {description}",
                ]
                # THE ARGUMENTS BEING APPROVED. Above the verbs, not below them:
                # for `type_text` the arguments ARE the decision, and a prompt
                # that puts the answer options before the thing being decided
                # invites the reflex answer. Already redacted and truncated at
                # construction — `action.arguments` is never raw.
                arg_lines = format_arguments(action.arguments)
                if arg_lines:
                    lines.append("With:")
                    lines.extend(arg_lines)
                lines += [
                    "",
                    "/approve — approve this ONCE (or /deny)",
                ]
                if extents:
                    lines.append(
                        "/remember — options that create a lasting grant"
                    )
                # ``/approve all`` is offered ONLY when it differs from
                # ``/approve``, and never without its extent. See the module note
                # on why it is not hidden behind /remember: it creates no grant.
                n_pending = len(self.pending)
                if n_pending > 1:
                    lines.append(
                        f"/approve all — approve the {n_pending} pending requests, "
                        f"once each; creates no lasting grant"
                    )
                lines += [
                    "",
                    f"Expires in {_humanise_window(self._timeout)} if unanswered.",
                    f"id: {request_id} (only needed if several are pending)",
                ]
                msg = "\n".join(lines)
                try:
                    await self._telegram.send(target_chat, msg, parse_mode=None)
                except Exception as exc:
                    logger.warning("Failed to send approval request: %s", exc)

            # Wait for response or timeout. The pop is in a FINALLY (D14): a
            # caller cancelled while it waited — a stopped desktop task, a
            # shut-down turn — used to leave its request pending forever, still
            # answerable, with nothing waiting on the answer.
            async with self._worker_clock_for(action):
                await self._wait_for_answer(action, request_id, target_chat)
        except BaseException:
            # The asker was cancelled (a CancelledError is not an Exception), or failed, before or while it waited:
            # the turn that raised this request ended (a stopped turn, a parent whose subagent was waiting, a
            # shut-down loop, a worker whose call dropped). Nothing is left to act on an answer, so say so the way a
            # worker's end does (``withdraw``): every client drops the card, the chat that was asked is told, and a
            # resolution row is written. A request that already has an answer keeps it (``withdraw`` leaves it).
            await self._withdraw_asker_gone(request_id)
            raise
        finally:
            self.pending.pop(request_id, None)
        if action._result == ApprovalResult.APPROVED:
            from prometheus.engine.tool_context import APPROVAL_REQUEST_ID
            APPROVAL_REQUEST_ID.set((action.tool_name, request_id))
        return action._result

    async def _withdraw_asker_gone(self, request_id: str) -> None:
        """Withdraw a request whose asker was cancelled. Shielded, and never raises: this runs on the way out of a
        cancelled task, and failing to tell the clients must not mask the cancellation."""
        try:
            await asyncio.shield(self.withdraw(request_id, why=ASKER_ENDED_REASON))
        except Exception:  # noqa: BLE001 - best effort on the way out
            logger.warning("could not withdraw approval %s after its asker ended", request_id, exc_info=True)

    async def _wait_for_answer(self, action: PendingAction, request_id: str,
                               target_chat) -> None:
        try:
            await asyncio.wait_for(action._event.wait(), timeout=self._timeout)
        except asyncio.TimeoutError:
            action._result = ApprovalResult.TIMEOUT
            # SPRINT-CONSENT Phase 4 — EXPIRY MUST NOTIFY.
            #
            # This popped the request in the `finally` below and said nothing.
            # The operator's only clue was a later, unrelated-looking "No
            # pending approval requests", which is why a 300-second expiry was
            # reported as a broken `/approve always` and cost hours to
            # diagnose. Silence on a security surface is the defect.
            from prometheus.permissions.audit import AuditDecision

            self._audit_resolution(action, AuditDecision.CONFIRM_TIMEOUT)
            self._remember_end(request_id, "expired")
            await self._notify_expiry(action, target_chat)
            await self._emit("approval_resolved", {
                "request_id": request_id, "resolution": "expired",
            })

    async def _notify_expiry(self, action: PendingAction, chat_id) -> None:
        """Tell the operator the window closed, and what it was for."""
        if not (self._telegram and chat_id):
            return
        target = action.grant_file_path or action.grant_command or "(no target)"
        window = _humanise_window(self._timeout)
        msg = (
            f"Approval EXPIRED — not approved.\n"
            f"Tool: {action.tool_name}\n"
            f"Target: {target}\n"
            f"Request {action.request_id} went unanswered for {window} and "
            f"has been withdrawn. The action did NOT run.\n"
            f"Ask again if you still want it."
        )
        try:
            await self._telegram.send(chat_id, msg, parse_mode=None)
        except Exception as exc:  # pragma: no cover - notify is best-effort
            logger.warning("Failed to send approval-expiry notice: %s", exc)

    def _audit_resolution(
        self,
        action: PendingAction,
        decision,
        *,
        scope: str | None = None,
        grant=None,
        by=None,
    ) -> None:
        """Write the resolution row. SPRINT-CONSENT Phase 3.

        THE MISSING WRITE. ``AuditDecision.CONFIRM_APPROVED`` and
        ``CONFIRM_REJECTED`` were defined in ``audit.py`` and referenced
        NOWHERE in ``src/``. The request half wrote (``checker.py`` logs
        CONFIRM_PENDING three times); the resolution half wrote nothing. So
        the accountability record held 24,048 rows across four months —
        23,858 allow, 79 confirm_pending, 111 deny — and **zero resolutions
        against at least six demonstrated approvals.** It could say what was
        asked and never what was decided.

        ``scope`` is what permanently closes the "never invoked vs invoked
        and dropped" ambiguity: an ``always`` that writes no grant is now
        visible here instead of being indistinguishable from silence. That
        ambiguity previously cost a live probe to resolve.

        Best-effort: telemetry must never turn a resolved approval into an
        exception. The queue reaches the logger through the gate rather than
        holding its own, so there is one audit store, not two.
        """
        gate = getattr(self, "_security_gate", None)
        audit = getattr(gate, "_audit", None) if gate is not None else None
        if audit is None:
            return
        bits = [f"request={action.request_id}", f"scope={scope or 'once'}"]
        if grant is not None:
            bits.append(f"grant={grant.grant_id} ({grant.describe()})")
        else:
            bits.append("grant=none")
        target = action.grant_file_path or action.grant_command or ""
        try:
            audit.log(
                tool_name=action.tool_name,
                decision=decision,
                trust_level=getattr(gate, "_mode_trust_level", lambda: 0)(),
                reason=f"{decision.value}: " + ", ".join(bits),
                tool_input=target or None,
                # WHO answered (W4, record step). The column existed all
                # along and this row never filled it. None only on expiry,
                # where nobody answered.
                user_id=by.label if by is not None else None,
            )
        except Exception:  # pragma: no cover - audit must not mask a decision
            logger.debug("approval audit write failed", exc_info=True)

    async def approve(
        self, request_id: str, *, by: Approver,
        scope: str | None = None, grant=None,
    ) -> bool:
        """Approve a pending action. Returns True if found and approved.

        ``by`` is REQUIRED: every answer records who gave it (W4). A chat
        gateway's answer counts only when it is the owner's
        (:attr:`Approver.not_the_owner`): the backstop for any path that
        reaches the queue without the /approve core's own check. REST answers
        are not refused here.
        """
        from prometheus.permissions.audit import AuditDecision

        if by.not_the_owner:
            logger.warning("approval %s: refused an answer from %s, who is not the owner", request_id, by.label)
            return False

        # BEFORE any mutation, so a raise leaves the request PENDING and it
        # times out into a denial rather than half-resolving. Unreachable
        # through __init__ now; this covers what bypasses __init__ entirely --
        # a duck-typed double, or anything that clears the attribute later.
        # Reporting success while storing nothing is the defect this
        # subsystem exists to prevent, so it must not be survivable inside
        # the consent path itself.
        if scope is not None and scope != SCOPE_ONCE:
            if getattr(self, "_security_gate", None) is None:
                raise RuntimeError(
                    f"approve(scope={scope!r}) on a queue with no "
                    f"SecurityGate: the grant cannot be recorded and no "
                    f"resolution row can be written. Refusing, rather than "
                    f"returning True -- which is what made this silent."
                )
        action = self.pending.get(request_id)
        if action is None or request_id in self._finished:
            # Gone, or already answered and waiting for its waiter to pop it: a second answer resolves nothing.
            return False
        # ACP IS A LOWER-TRUST CHANNEL (the approval rule, decided 2026-11-25).
        # A paired ACP client may approve ordinary actions; anything CRITICAL
        # (permissions/critical.py — desktop, hold lifts, cut arguments, long
        # descriptions, the owner's critical lists) is answered only from a
        # paired Beacon device or the owner's chat, never over ACP. Refused
        # HERE, in the one queue every surface reaches, so no route can forget
        # it; the request stays PENDING for a person to answer.
        if by.kind == _approver.ACP and is_critical(action):
            logger.warning("approval %s: refused a CRITICAL approval over ACP from %s", request_id, by.label)
            return False
        # ACP APPROVALS ARE ONCE ONLY (D13 amended 2026-11-26). An ACP answer
        # never carries a lasting scope and never creates a remembered grant:
        # lasting grants come only from Beacon or the owner's chat. Refused
        # here, before any mutation, so no surface can mint or persist a grant
        # from an ACP answer — the request stays PENDING for a person.
        if by.kind == _approver.ACP and ((scope is not None and scope != SCOPE_ONCE) or grant is not None):
            logger.warning("approval %s: refused a lasting scope/grant over ACP from %s", request_id, by.label)
            return False
        # ONCE-ONLY REQUESTS (always_ask, unattended bot pauses, memory/private,
        # mismatched bot session): never accept a lasting scope or grant from ANY
        # caller — enforced HERE in the queue so direct callers cannot diverge
        # from REST / Telegram.
        if getattr(action, "once_only", False) and (
            (scope is not None and scope != SCOPE_ONCE) or grant is not None
        ):
            logger.warning(
                "approval %s: refused lasting scope=%r/grant on once_only request from %s",
                request_id, scope, by.label,
            )
            return False
        action._result = ApprovalResult.APPROVED
        action._event.set()
        self._remember_end(request_id, "approved")
        self._audit_resolution(
            action, AuditDecision.CONFIRM_APPROVED, scope=scope, grant=grant,
            by=by,
        )
        await self._emit("approval_resolved", {
            "request_id": request_id, "resolution": "approved", "scope": scope,
            "approved_by": by.to_record(),
            "answered_on": by.answered_on,
        })
        return True

    async def deny(self, request_id: str, *, by: Approver) -> bool:
        """Deny a pending action. Returns True if found and denied.

        ``by`` is REQUIRED, as for :meth:`approve`, and a chat gateway's
        answer counts only when it is the owner's.
        """
        from prometheus.permissions.audit import AuditDecision

        if by.not_the_owner:
            logger.warning("approval %s: refused a denial from %s, who is not the owner", request_id, by.label)
            return False
        action = self.pending.get(request_id)
        if action is None or request_id in self._finished:
            return False
        action._result = ApprovalResult.DENIED
        action._event.set()
        self._remember_end(request_id, "denied")
        self._audit_resolution(action, AuditDecision.CONFIRM_REJECTED, by=by)
        await self._emit("approval_resolved", {
            "request_id": request_id, "resolution": "denied",
            "denied_by": by.to_record(),
            "answered_on": by.answered_on,
        })
        return True

    def list_pending(self) -> list[PendingAction]:
        """Return all pending approval requests: those with no answer yet.

        A request that has an answer is not pending, whether or not its waiter has popped it from ``pending`` yet
        (``_finished`` holds it from the moment it is answered, expired or withdrawn), so a client is never shown a
        card that cannot be answered."""
        return [a for rid, a in self.pending.items() if rid not in self._finished]

    # -- withdrawal: the asker is gone ------------------------------------------------------------------------------

    async def withdraw(self, request_id: str, *, why: str) -> bool:
        """End a pending request because whatever asked can no longer act on an answer (a worker that ended, a daemon
        going down). True if it was pending.

        It resolves as a DENIAL for anything still waiting on it: there is deliberately no new ``ApprovalResult``,
        because callers check DENIED and TIMEOUT and read anything else as approved. Everyone is told it is gone:
        ``approval_resolved`` with ``resolution: "withdrawn"`` and *why* (every client drops the card), a notice to the
        chat that was asked, and a resolution row. A later approve or deny finds nothing (``finished`` says why).
        """
        from prometheus.permissions.approver import in_process
        from prometheus.permissions.audit import AuditDecision

        action = self.pending.pop(request_id, None)
        if action is None:
            return False
        if request_id in self._finished:
            # Already answered (or expired) and only waiting for its waiter to pop it: that answer stands. A
            # withdrawal must not turn an approval into a denial after the fact, or tell clients a second story.
            return False
        action._result = ApprovalResult.DENIED
        action._event.set()
        self._remember_end(request_id, "withdrawn", why)
        self._audit_resolution(action, AuditDecision.CONFIRM_REJECTED, by=in_process(f"withdrawn: {why}"))
        logger.info("approval %s withdrawn (%s)", request_id, why)
        await self._notify_withdrawn(action, why)
        await self._emit("approval_resolved", {"request_id": request_id, "resolution": "withdrawn", "reason": why})
        return True

    async def withdraw_worker(self, worker_task_id: str, *, why: str) -> list[str]:
        """Withdraw every pending request a worker raised (its process ended). Returns their ids."""
        ids = [a.request_id for a in list(self.pending.values()) if a.worker_task_id == worker_task_id]
        return [rid for rid in ids if await self.withdraw(rid, why=why)]

    async def withdraw_bot(self, bot_id: str, *, why: str) -> list[str]:
        """Withdraw every pending request raised by *bot_id* (bot disabled, deleted, or tightened). Returns their ids."""
        ids = [a.request_id for a in list(self.pending.values()) if getattr(a, "bot_id", None) == bot_id]
        return [rid for rid in ids if await self.withdraw(rid, why=why)]

    async def withdraw_all(self, *, why: str) -> list[str]:
        """Withdraw everything pending (the daemon is going down). Returns the ids."""
        return [rid for rid in list(self.pending) if await self.withdraw(rid, why=why)]

    async def _notify_withdrawn(self, action: PendingAction, why: str) -> None:
        chat_id = action.notify_chat
        if not (self._telegram and chat_id):
            return
        msg = (f"Approval WITHDRAWN — {why}.\n"
               f"Tool: {action.tool_name}\n"
               f"Request {action.request_id} is no longer active, and the action did NOT run. "
               f"There is nothing left to approve.")
        try:
            await self._telegram.send(chat_id, msg, parse_mode=None)
        except Exception as exc:  # pragma: no cover - notify is best-effort
            logger.warning("Failed to send approval-withdrawn notice: %s", exc)


#: Why everything still pending is withdrawn when the daemon stops (a restart re-execs it: the queue is memory only).
SHUTDOWN_REASON = "the daemon is shutting down"

#: Why a request is withdrawn when whatever was waiting on it is cancelled (a turn that ended, a parent of a subagent).
ASKER_ENDED_REASON = "the turn that asked ended"


async def withdraw_pending_for_shutdown(queues: Any, why: str = SHUTDOWN_REASON) -> None:
    """The graceful shutdown's step: every queue withdraws what is pending, while Telegram and the sockets can still
    say so. Never raises (a shutdown must finish), and each queue is tried whatever another did."""
    for queue in queues or ():
        withdraw_all = getattr(queue, "withdraw_all", None)
        if withdraw_all is None:
            continue
        try:
            await asyncio.wait_for(withdraw_all(why=why), timeout=5)
        except Exception:  # noqa: BLE001 - best effort on the way down
            logger.warning("could not withdraw pending approvals at shutdown", exc_info=True)


class ApprovalQueues:
    """Two queues, one answer surface (computer-use v1.1, the door).

    Desktop prompts live in their own queue — the computer approval channel
    (``computer/approvals.py``) — so the operator's
    ``security.approval_queue.enabled`` keeps its meaning for every other
    tool. But a person answers both from the same ``/approve``, ``/deny``,
    ``/pending`` and ``POST /api/approvals/{id}/...``, so the surfaces are
    handed this instead of either queue: it shows both queues' pending
    requests and sends each answer to the queue that holds it.

    Built ONLY when computer use is on. Off, every surface gets exactly the
    queue it had before.

    ``pending`` is a merged SNAPSHOT (a plain dict, as readers expect); write
    to the owning queue, never to it.
    """

    def __init__(self, *queues: Any) -> None:
        self._queues = [q for q in queues if q is not None]
        if not self._queues:
            raise ValueError("ApprovalQueues needs at least one queue")

    @property
    def queues(self) -> list[Any]:
        return list(self._queues)

    @property
    def pending(self) -> dict[str, PendingAction]:
        merged: dict[str, PendingAction] = {}
        for q in self._queues:
            merged.update(getattr(q, "pending", {}) or {})
        return merged

    def owner_of(self, request_id: str) -> Any | None:
        for q in self._queues:
            if request_id in (getattr(q, "pending", {}) or {}):
                return q
        return None

    def origin_of(self, request_id: str) -> tuple[str | None, bool] | None:
        """The first queue that knows where this request came from (see ``ApprovalQueue.origin_of``)."""
        for q in self._queues:
            found = getattr(q, "origin_of", lambda _rid: None)(request_id)
            if found is not None:
                return found
        return None

    def list_pending(self) -> list[PendingAction]:
        """Each queue's own pending requests (its ``list_pending`` leaves out any that already has an answer)."""
        merged: dict[str, PendingAction] = {}
        for q in self._queues:
            lister = getattr(q, "list_pending", None)
            if lister is not None:
                merged.update({a.request_id: a for a in lister()})
        return list(merged.values())

    @property
    def _security_gate(self) -> Any:
        return getattr(self._queues[0], "_security_gate", None)

    @property
    def signal_bus(self) -> Any:
        return getattr(self._queues[0], "signal_bus", None)

    @property
    def timeout_seconds(self) -> float:
        return self._queues[0].timeout_seconds

    def _for(self, action: PendingAction) -> Any:
        return self.owner_of(action.request_id) or self._queues[0]

    def serialize_pending(self, action: PendingAction, *, include_card: bool = True) -> dict:
        return self._for(action).serialize_pending(action, include_card=include_card)

    def expires_at(self, action: PendingAction) -> float:
        return self._for(action).expires_at(action)

    async def approve(self, request_id: str, *, by: Approver,
                      scope: str | None = None, grant=None) -> bool:
        owner = self.owner_of(request_id)
        if owner is None or by.not_the_owner:  # the desktop channel included: a chat answer is the owner's or nothing
            return False
        return await owner.approve(request_id, by=by, scope=scope, grant=grant)

    async def deny(self, request_id: str, *, by: Approver) -> bool:
        owner = self.owner_of(request_id)
        if owner is None or by.not_the_owner:
            return False
        return await owner.deny(request_id, by=by)

    def finished(self, request_id: str) -> tuple[str, str] | None:
        for q in self._queues:
            found = getattr(q, "finished", lambda _rid: None)(request_id)
            if found is not None:
                return found
        return None

    async def withdraw(self, request_id: str, *, why: str) -> bool:
        owner = self.owner_of(request_id)
        if owner is None:
            return False
        return await owner.withdraw(request_id, why=why)

    async def withdraw_worker(self, worker_task_id: str, *, why: str) -> list[str]:
        withdrawn: list[str] = []
        for q in self._queues:
            withdrawn += await q.withdraw_worker(worker_task_id, why=why)
        return withdrawn

    async def withdraw_bot(self, bot_id: str, *, why: str) -> list[str]:
        withdrawn: list[str] = []
        for q in self._queues:
            fn = getattr(q, "withdraw_bot", None)
            if callable(fn):
                withdrawn += await fn(bot_id, why=why)
        return withdrawn

    async def withdraw_all(self, *, why: str) -> list[str]:
        withdrawn: list[str] = []
        for q in self._queues:
            withdrawn += await q.withdraw_all(why=why)
        return withdrawn


def worker_queue(surface: Any) -> Any | None:
    """The queue a spawned worker's request is filed in: the gate-wide queue when there is one.

    A worker's request is an ordinary tool-approval request, answered under the rules of the gate-wide queue (a
    device token, never the API token: ``approve_action``). The desktop channel and the hold-lift channel are
    queues of their OWN prompts, answered only by a person marked for them; a worker's request filed there (what
    ``queues[0]`` gave when ``security.approval_queue.enabled`` is false, which is how Prometheus ships: the
    hold-lift channel is always built) met their person check, and an owner device with no computer-use mark was
    refused. So the gate-wide queue is looked for first, through any nesting. With none, a channel still hosts the
    request (a worker can still ask), and the channel does not person-check what is not its own prompt.
    """
    flat: list[Any] = []

    def walk(q: Any) -> None:
        if q is None:
            return
        inner = getattr(q, "queues", None)
        if inner is not None and not hasattr(q, "request_approval"):
            for sub in inner:
                walk(sub)
        else:
            flat.append(q)

    walk(surface)
    askable = [q for q in flat if hasattr(q, "request_approval")]
    for q in askable:
        if not getattr(q, "own_prompts_only", False):
            return q
    return askable[0] if askable else None


def is_desktop_request(action: Any) -> bool:
    """A desktop task's prompt — skipped by every "approve all" (W2)."""
    return getattr(action, "task_id", None) is not None


def is_worker_request(action: Any) -> bool:
    """A spawned worker's request — answered on its own, like a desktop prompt."""
    return getattr(action, "worker_task_id", None) is not None


#: Tools whose approval text IS the owner's private content (a memory entry): pushed with no content, and never
#: part of "approve all" (GHSA-f68r-xfv4-83fr).
PRIVATE_APPROVAL_TOOLS = frozenset({"memory"})


def is_private_request(action: Any) -> bool:
    """A request whose text is the owner's own content, read on its own and never pushed."""
    return getattr(action, "tool_name", None) in PRIVATE_APPROVAL_TOOLS


def is_hold_request(action: Any) -> bool:
    """A request to lift a device's hold — answered on its own, by a person, like a desktop prompt."""
    return getattr(action, "hold_device_id", None) is not None
