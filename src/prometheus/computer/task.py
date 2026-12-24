"""The door: one person-started desktop task, start to stop (design §5.1).

    a person ─► bind(app) ─► start(goal) ─► [stop? → window? → loop.step] × N ─► end
                    │                               │
                    └── Binding ◄── SessionConsent ◄┘  (the loop's approver)

WHAT THIS MODULE IS, AND IS NOT
--------------------------------
* It is how a PERSON starts computer use: from Telegram (``/computer``), from
  Beacon (``PUT /api/sessions/{id}/computer`` then ``POST
  /api/computer/tasks``). Every surface funnels into
  :meth:`ComputerTaskRunner.start`.
* It is NOT a tool. Nothing here registers anything; ``computer.registered``
  stays 0 with the switch on or off (``tests/test_computer_registration_pin.py``).
  Registering ``computer_task`` for a model is L1, a separate ruling.

WHO (W3) — :mod:`prometheus.computer.door`. Only a person's credential binds
an app or starts a task, and never from inside a tool call.

WHAT THE APP PICK COVERS (W2)
-----------------------------
The answer to "which app may I use?" is a :class:`Binding` — and it is the
consent. It covers ``click`` and ``press_key`` with Tab or Escape, in that
app, on that target, in the background, with positively NO web content
(site ``-``). "That app" is the app under any name it was resolved by when
the person picked it ("Text Editor" is also ``gnome-text-editor``), never
under a launcher many apps share (``python3``, ``flatpak``). Everything else
asks every time, approve-once:

* Return (it activates whatever has focus, a default "Send" included);
* setting or typing text, and menus — a menu verb, or a click on a menu item;
* a label on the high-consequence list (Send, Delete, Pay, …);
* anything whose site is not ``-``;
* and once the per-task approval ceiling is reached, nothing more is asked:
  the task ends.

The gate is unchanged. ``SessionConsent`` is the loop's ``approve`` callback:
it re-derives the extent with the gate's own ``computer_extent_for`` and
either answers from the binding (writing an audit row naming it) or asks the
person through the computer approval channel.

THE FENCE (``before_act``, from #653)
-------------------------------------
A remembered grant lets the gate allow an action WITHOUT asking anyone, so
the per-action checks that must hold anyway run in the loop's synchronous
``before_act`` seam — with no await between it and the dispatch: the stop,
the key set, the high-consequence and menu rule, and the ceiling. A label
that always asks, under a grant that cannot ask, is REFUSED.

STOP (§5.1.7)
-------------
Cooperative and honest. A stop is checked before each step, by
``SessionConsent`` on entry and on return, and in ``before_act``, the last
synchronous point before dispatch; pending prompts are denied
(``deny_task``). No new action starts after a stop is acknowledged. One
already-dispatched driver call cannot be recalled and may still land — the
task says so ("in flight at stop") rather than claiming an instant stop.
"""

from __future__ import annotations

import asyncio
import datetime as _dt
import logging
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, Awaitable, Callable, Mapping

from pydantic import BaseModel

from prometheus.computer.actions import schema_for
from prometheus.computer.chooser import (
    KIND_CLICK,
    KIND_KEY,
    KIND_SET,
    RuleChooser,
    goal_key,
    goal_kind_and_words,
    is_single_action_goal,
    normalise_key,
)
from prometheus.computer.discovery import (
    RESOLVED,
    AppIdentity,
    AppRecord,
    WindowRecord,
    is_shared_launcher,
    resolve_app,
    resolve_window,
)
from prometheus.computer.door import (
    AgentPaused,
    ComputerUseOff,
    InToolContext,
    IntegrationDown,
    NeedsConsent,
    PersonCheck,
    PrivateTargetRefused,
    TaskBusy,
)
from prometheus.computer.privacy import (
    PrivacyConfig,
    extract_browser_url,
    private_target_reason,
)
from prometheus.computer.loop import VERB_FOR_TOOL_NAME, ComputerUseLoop
from prometheus.computer.types import (
    Observation,
    is_content_or_document_role,
)
#: PR 6b: the pre-capture tri-state, imported under local names so this module
#: does not shadow its own `capture` verb.
from prometheus.computer.thumbnails import (
    CAPTURE as THUMB_CAPTURE,
    NONE as THUMB_NONE,
    SKIP as THUMB_SKIP,
)
from prometheus.engine.tool_context import in_tool_execution
from prometheus.permissions.approval_queue import ApprovalResult
from prometheus.permissions.approver import Approver, in_process
from prometheus.permissions.computer_extent import (
    computer_extent_for,
    normalise_term,
)
from prometheus.permissions.computer_schema import (
    DELIVERY_BACKGROUND,
    SITE_NONE,
)

logger = logging.getLogger(__name__)

# ── floors (deliberately not config keys, design §5.3.4) ────────────────────

#: What a binding covers besides clicks. The press_key extent does not name
#: the key, and the key set includes backspace and delete, so the KEY is
#: checked here.
BINDING_KEYS: frozenset[str] = frozenset({"tab", "escape"})

#: A Beacon binding lasts for the session, at most this long (the same
#: figure Cua uses for its browser-profile grants).
MAX_BINDING_SECONDS = 8 * 3600

#: An answer that took longer than this was given about a window that may
#: have changed: the step is dropped and the next one looks again and asks.
APPROVAL_WAIT_FLOOR_S = 30.0

#: App text is capped where it crosses a boundary (the prompt, the log).
APP_TEXT_CAP = 120

#: Labels that always ask, even when the binding covers the verb and even
#: under a remembered grant. Cua RFC 4268's risk tags, as data. A denylist on
#: app text: a mitigation, not a control — Return and payload verbs ask
#: regardless, because no label list can see what Return would activate.
#: Includes NFKD-folded Latin-script equivalents (DE/FR/ES/IT/PT/NL/PL/TR/SV).
HIGH_CONSEQUENCE: tuple[str, ...] = (
    # English
    "send", "delete", "remove", "pay", "transfer", "purchase", "submit",
    "confirm", "sign",
    # German (NFKD-folded)
    "senden", "absenden", "loschen", "entfernen", "verwerfen", "kaufen",
    "bezahlen", "veroffentlichen", "bestellen", "uberweisen", "uberschreiben",
    "abmelden", "kundigen",
    # French
    "envoyer", "supprimer", "effacer", "acheter", "payer", "publier",
    "deconnecter", "desabonner", "resilier",
    # Spanish
    "enviar", "eliminar", "borrar", "comprar", "pagar", "publicar",
    # Italian
    "invia", "elimina", "cancella", "acquista", "paga", "pubblica",
    "disconnetti",
    # Portuguese
    "apagar", "excluir", "remover",
    # Dutch
    "verzenden", "verstuur", "verwijder", "kopen", "betalen", "opzeggen",
    "uitloggen",
    # Polish / Swedish / Turkish (short "sil" lives in _HIGH_CONSEQUENCE_EXACT)
    "wyslij", "usun", "zaplac", "skicka", "radera", "gonder",
)

#: Short high-consequence words matched strictly by full token equality so they
#: never false-trigger on common English prefixes (e.g. Turkish "sil" vs "Silent").
_HIGH_CONSEQUENCE_EXACT: frozenset[str] = frozenset({"sil", "silmek"})

_LATIN_PREFOLD = str.maketrans({
    "ł": "l", "Ł": "l",
    "ø": "o", "Ø": "o",
    "đ": "d", "Đ": "d",
    "ß": "ss",
    "ı": "i",
})

#: Non-Latin high-consequence button labels (Japanese, Chinese, Korean,
#: Russian, Hebrew, Arabic) matched as substrings after NFKD + Cf/Mn/Cc strip
#: and whitespace removal (catches visually spaced CJK labels like "送 信").
_HIGH_CONSEQUENCE_SCRIPTS: tuple[str, ...] = (
    # Japanese
    "送信", "削除", "購入", "支払", "注文", "ログアウト", "上書き", "保存しない",
    # Chinese (Simplified & Traditional)
    "发送", "發送", "傳送", "删除", "刪除", "购买", "購買", "付款",
    "发布", "發佈", "退出登录", "登出",
    # Korean
    "보내기", "삭제", "구매", "결제", "게시", "주문", "로그아웃",
    # Russian
    "отправить", "удалить", "купить", "оплатить", "опубликовать", "заказать",
    # Hebrew
    "שלח", "מחק", "קנה", "שלם", "פרסם",
    # Arabic
    "إرسال", "حذف", "شراء", "دفع", "نشر",
)

#: Exact finite verb inflections a person may explicitly forbid in their goal
#: ("don't send it", 'don't click "Send"', "not to close", "without saving or closing").
_FORBIDDEN_VERB_MAP: dict[str, str] = {
    "send": "send", "sending": "send", "resend": "send", "resending": "send",
    "post": "post", "posting": "post",
    "submit": "submit", "submitting": "submit",
    "publish": "publish", "publishing": "publish",
    "share": "share", "sharing": "share",
    "reply": "reply", "replying": "reply",
    "tweet": "tweet", "tweeting": "tweet",
    "repost": "repost", "reposting": "repost",
    "delete": "delete", "deleting": "delete",
    "remove": "remove", "removing": "remove",
    "buy": "buy", "buying": "buy",
    "purchase": "purchase", "purchasing": "purchase",
    "order": "order", "ordering": "order",
    "pay": "pay", "paying": "pay",
    "save": "save", "saving": "save", "autosave": "save",
    "close": "clos", "closing": "clos",
    "quit": "quit", "quitting": "quit",
}
_FORBIDDEN_CLAUSE_RE = re.compile(
    r"\b(?:don['’]?t|do\s+not|never|without|not\s+to)\b([^,.;\n!?]{1,80})",
    re.IGNORECASE,
)
#: Boundary words inside a negation clause that start a new positive clause.
_FORBIDDEN_CLAUSE_STOP: frozenset[str] = frozenset({
    "but", "instead", "just", "only", "then", "however",
})
#: Idioms that use a negative word as an encouraging/positive request rather
#: than forbidding the verb that follows ("don't forget to send it",
#: "don't hesitate to reply", "don't stop until you submit", "why don't you send").
_POSITIVE_NEGATION_IDIOM_RE = re.compile(
    r"\b(?:"
    r"(?:don['’]?t|do\s+not)\s+(?:forget|hesitate)\s+to\b|"
    r"(?:don['’]?t|do\s+not)\s+stop\s+until\b|"
    r"why\s+(?:don['’]?t|do\s+not)\s+(?:you|we)\b"
    r")",
    re.IGNORECASE,
)
#: Double-negation idiom ("don't close/quit/leave/exit ... without saving")
#: where "without saving" means DO save rather than forbidding save.
_DOUBLE_NEGATION_WITHOUT_SAVE_RE = re.compile(
    r"\b(?:don['’]?t|do\s+not|never)\b[^,.;\n!?]{0,40}\b(?:close|closing|quit|quitting|leave|leaving|exit|exiting)\b"
    r"[^,.;\n!?]{0,40}\bwithout\s+saving\b",
    re.IGNORECASE,
)
_DELETE_KEYS: frozenset[str] = frozenset({"delete", "backspace", "kp_delete"})

_MENU_ROLES: frozenset[str] = frozenset({"menu", "menu item", "menu bar",
                                        "menubar", "menuitem"})

#: Roles that wrap a confirmation dialog/alert. A plain "OK" or "Yes" button
#: inside a dialog whose own label or prompt text carries a high-consequence
#: word ("Delete account?") must ask just as if the button itself said Delete.
_DIALOG_ROLES: frozenset[str] = frozenset({
    "dialog", "alert", "alertdialog", "sheet", "option pane",
    "confirmation", "file chooser",
})
_DIALOG_TEXT_ROLES: frozenset[str] = frozenset({
    "label", "static text", "statictext", "static",
    "heading", "caption", "alert",
})
_MAX_DIALOG_DEPTH = 64
_MAX_DIALOG_DESCENDANTS = 256
_MAX_DIALOG_LABELS = 64

#: Verbs a binding never covers (payload or menu).
_ALWAYS_ASK_VERBS: frozenset[str] = frozenset({"type_text", "set_value",
                                              "invoke_menu"})

SCOPE_SESSION = "session"
SCOPE_TASK = "task"

#: The action kind each desktop tool performs, matched against the kind a
#: single-action goal asks for (#668). The chooser never sees these names.
_KIND_OF_TOOL = {
    "computer_click": KIND_CLICK,
    "computer_press_key": KIND_KEY,
    "computer_set_value": KIND_SET,
}

def _ran_the_goals_action(candidate: Any, goal_kind: str | None,
                          named_key: str | None) -> bool:
    """Did the step that just ran perform the one action the goal named (#668)?

    The step's kind must be the goal's kind: a click does not complete a fill.
    A key goal needs the SAME key: "press tab" is met by a Tab press, not an
    Escape press. Click and set goals are met by any step of their kind.
    """
    if candidate is None or _KIND_OF_TOOL.get(candidate.tool_name) != goal_kind:
        return False
    if goal_kind == KIND_KEY:
        pressed = normalise_key(str((candidate.arguments or {}).get("key", "")))
        return named_key is not None and pressed == named_key
    return True


OUTCOMES = ("done", "abstained", "stopped", "refused", "failed", "limit")


class ComputerTaskInput(BaseModel):
    """What a person asked for. Also the schema a future tool would take —
    registering it is L1, not v1.1."""

    goal: str
    #: "my editor", "gedit"; None → the binding's app, or ask.
    app: str | None = None
    #: The ONLY text that may be typed. Never extracted from ``goal``.
    text: str | None = None
    #: A declared target name; None → the single declared local target.
    target: str | None = None


@dataclass
class TaskLimits:
    max_steps: int = 20
    max_seconds: int = 600
    max_approvals: int = 10
    max_reobserve: int = 3

    @classmethod
    def from_config(cls, block: Mapping[str, Any] | None,
                    errors: list[str] | None = None) -> TaskLimits:
        out = cls()
        raw = block if isinstance(block, Mapping) else {}
        for key in ("max_steps", "max_seconds", "max_approvals",
                    "max_reobserve"):
            if key not in raw:
                continue
            value = raw[key]
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                if errors is not None:
                    errors.append(f"computer_use.task.{key} must be a positive "
                                  f"integer; using {getattr(out, key)}")
                continue
            setattr(out, key, value)
        return out


def _norm_role(role: Any) -> str:
    return str(role or "").strip().lower()


def _strip_invisible_and_control(text: str) -> str:
    """Drop Unicode Cf format characters (zero-width spaces/joiners, soft
    hyphens, bidi overrides) and non-whitespace Cc control characters (NUL,
    ANSI ESC, backspace, BEL) while preserving whitespace word boundaries."""
    out: list[str] = []
    for ch in text or "":
        cat = unicodedata.category(ch)
        if cat == "Cf":
            continue
        if cat == "Cc" and not ch.isspace():
            continue
        out.append(ch)
    return "".join(out)


def _is_dialog_role(role: Any) -> bool:
    r = _norm_role(role)
    return r in _DIALOG_ROLES or "dialog" in r or "alert" in r


def _clean_text(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", (text or "").translate(_LATIN_PREFOLD))
    cleaned_chars: list[str] = []
    for ch in decomposed:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Mn"):
            continue
        if cat == "Cc" and not ch.isspace():
            continue
        cleaned_chars.append(ch)
    return "".join(cleaned_chars).lower()


_FOLDED_SCRIPTS: tuple[tuple[str, str], ...] = tuple(
    (raw, "".join(_clean_text(raw).split())) for raw in _HIGH_CONSEQUENCE_SCRIPTS
)


def _words(text: str) -> list[str]:
    """Tokenize app text for high-consequence denylist matching.

    Runs NFKD first (with explicit pre-fold for non-decomposing Latin letters
    such as ł/ø/đ/ß/ı) and drops Cf (zero-width/bidi/soft-hyphen), Mn
    (combining marks, variation selectors, combining grapheme joiner), and
    non-whitespace Cc control characters before lowercasing and splitting.
    """
    cleaned = _clean_text(text)
    return [w for w in re.split(r"[^a-z0-9]+", cleaned) if w]


def high_consequence(label: str) -> str | None:
    """The high-consequence word a label carries, or None."""
    for word in _words(label):
        if word in _HIGH_CONSEQUENCE_EXACT:
            return word
        for risky in HIGH_CONSEQUENCE:
            if word.startswith(risky):
                return risky
    cleaned = _clean_text(label)
    if cleaned:
        compact = "".join(cleaned.split())
        for raw_script, folded_script in _FOLDED_SCRIPTS:
            if folded_script and folded_script in compact:
                return raw_script
    return None


def forbidden_verbs_for_goal(goal: str) -> tuple[str, ...]:
    """Verbs the person explicitly forbade in *goal* (e.g. "don't send it").

    Handles quoted/hyphenated targets ('don't click "Send"', 'don't re-send'),
    'not to <verb>', and compound/comma-separated clauses while skipping common
    positive idioms ('don't forget to send', 'don't hesitate to reply',
    'don't stop until you submit', 'why don't you send', and double-negation
    'don't close ... without saving').
    """
    cleaned = _clean_text(goal)
    if not cleaned:
        return ()
    # Strip double-negation "without saving" inside "don't close ... without saving"
    # so "close" remains forbidden while "save" is NOT falsely flagged.
    cleaned = _DOUBLE_NEGATION_WITHOUT_SAVE_RE.sub(
        lambda m: re.sub(r"\bwithout\s+saving\b", "", m.group(0), flags=re.IGNORECASE),
        cleaned,
    )
    # Neutralize encouraging/positive idioms so they don't trigger a false negation.
    cleaned = _POSITIVE_NEGATION_IDIOM_RE.sub(" ", cleaned)
    seen: list[str] = []
    for match in _FORBIDDEN_CLAUSE_RE.finditer(cleaned):
        tail = match.group(1)
        tokens = [w for w in re.split(r"[^a-z0-9]+", tail) if w]
        for idx, tok in enumerate(tokens):
            if idx >= 8 or tok in _FORBIDDEN_CLAUSE_STOP:
                break
            canon = _FORBIDDEN_VERB_MAP.get(tok)
            if canon and canon not in seen:
                seen.append(canon)
    return tuple(seen)


def ruled_out_by_goal(
    goal: str,
    *,
    verb: str | None,
    label: str = "",
    key: str = "",
    menu_path: tuple[str, ...] = (),
    dialog_labels: tuple[str, ...] = (),
) -> str | None:
    """Reason string if *goal* appears to forbid this action, else None.

    Treated like ``_label_asks``: forces an explicit approval prompt showing
    this reason (so a person can still confirm if the goal was misread), and
    refuses under a remembered grant where nothing can ask. Return/Enter is
    NOT blocked here because Return already always prompts via ``BINDING_KEYS``.
    """
    verbs = forbidden_verbs_for_goal(goal)
    if not verbs:
        return None
    texts = [t for t in (label, *menu_path, *dialog_labels) if t]
    for fverb in verbs:
        for text in texts:
            for word in _words(text):
                if word.startswith(fverb):
                    pretty = "close" if fverb == "clos" else fverb
                    return f"goal appears to forbid '{pretty}'"
    if verb == "press_key":
        norm_key = normalise_key(key)
        if norm_key in _DELETE_KEYS and ("delete" in verbs or "remove" in verbs):
            return f"goal appears to forbid 'delete' (key {key})"
    return None


def cap_app_text(text: str, cap: int = APP_TEXT_CAP) -> str:
    text = " ".join(_strip_invisible_and_control(str(text or "")).split())
    return text if len(text) <= cap else text[: cap - 1] + "…"


def binding_sentence(app: str, target: str, scope: str) -> str:
    """The sentence the person reads — exactly what the binding grants."""
    until = ("until you turn this off" if scope == SCOPE_SESSION
             else "for this task")
    return (
        f"Prometheus may click and press Tab/Escape in {app} on {target}, in "
        f"the background, and read everything shown in its windows (not just "
        f"the front one), {until}. Return, typing, menus and anything on a "
        f"web page ask every time, and so do buttons like Send, Delete or "
        f"Pay."
    )


@dataclass
class Binding:
    """A person's answer to "which app may I use?" — the consent (W2)."""

    binding_id: str
    session_id: str
    target: str
    app: str
    scope: str
    set_by: dict[str, str]
    created_at: float
    expires_at: float
    task_id: str | None = None
    #: The app as it was resolved when the person picked it: every name it
    #: goes by. Not shown anywhere — the person reads ``app``.
    identity: AppIdentity | None = None

    def expired(self, now: float) -> bool:
        return now >= self.expires_at

    def _app_names(self) -> set[str]:
        """The app terms this pick covers: the name the person picked, and
        the app's other names — except a launcher many apps share.

        ⚠ THE SAME APP, NOT A WIDER ONE. The driver may name a window's app
        by its executable (``gnome-text-editor``) where the person picked its
        display name ("Text Editor"); without this, every click and Tab in the
        picked app asked. A shared launcher (``python3``, ``flatpak``) is not
        accepted: there is no pid here, so it would cover every app started
        the same way."""
        names = {normalise_term(self.app)}
        if self.identity is not None:
            names |= {normalise_term(n) for n in self.identity.names
                      if not is_shared_launcher(n)}
        return names

    def covers(self, extent: Any, arguments: Mapping[str, Any]) -> bool:
        """Does THIS answer cover THIS extent? Anything not positively
        covered asks — see the module docstring for the list."""
        if extent is None:
            return False
        if extent.target != self.target:
            return False
        if normalise_term(extent.app) not in self._app_names():
            return False
        if extent.site != SITE_NONE or extent.delivery != DELIVERY_BACKGROUND:
            return False
        if extent.payload_params:
            return False
        if extent.verb == "click":
            return True
        if extent.verb == "press_key":
            return str(arguments.get("key", "")).lower() in BINDING_KEYS
        return False

    def sentence(self) -> str:
        return binding_sentence(self.app, self.target, self.scope)

    def as_dict(self) -> dict[str, Any]:
        return {
            "state": "on", "session_id": self.session_id,
            "target": self.target, "app": self.app,
            "describes": self.sentence(), "scope": self.scope,
            "covers": ["click", "press_key:tab", "press_key:escape"],
            "set_by": {"surface": self.set_by.get("surface", "")},
            "expires_at": self.expires_at,
        }


@dataclass
class ComputerTask:
    task_id: str
    session_id: str
    goal: str
    app: str
    target: str
    surface: str
    started_by: Approver
    text: str | None = None
    chat_id: int | None = None
    status: str = "running"
    outcome: str | None = None
    reason: str = ""
    steps: int = 0
    approvals: int = 0
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None
    stop_requested: bool = False
    in_flight_at_stop: bool = False
    _handle: asyncio.Task | None = field(default=None, repr=False)

    def as_dict(self) -> dict[str, Any]:
        """For the REST status route. No element, no token, no typed text."""
        return {
            "task_id": self.task_id, "session_id": self.session_id,
            "app": self.app, "target": self.target, "goal": self.goal,
            "surface": self.surface, "status": self.status,
            "outcome": self.outcome, "reason": self.reason,
            "steps": self.steps, "approvals": self.approvals,
            "started_at": self.started_at, "ended_at": self.ended_at,
            "in_flight_at_stop": self.in_flight_at_stop,
            "text_chars": len(self.text) if self.text else 0,
        }


class _SeeingDriver:
    """The task's driver, unchanged — except that it remembers the last few
    observations, so consent can see WHICH element an approval is about
    (its role and label) from the snapshot the candidate was built from."""

    def __init__(self, driver: Any) -> None:
        self._driver = driver
        self._seen: dict[str, Observation] = {}
        self._trees: dict[str, tuple[dict[int, Any], dict[int, list[Any]]]] = {}
        self._order: list[str] = []

    def observe(self, target: str, app: str, pid: int, window_id: int):
        obs = self._driver.observe(target, app, pid, window_id)
        sid = getattr(obs, "snapshot_id", None)
        if sid:
            self._seen[sid] = obs
            self._trees.pop(sid, None)
            self._order.append(sid)
            while len(self._order) > 4:
                evicted = self._order.pop(0)
                self._seen.pop(evicted, None)
                self._trees.pop(evicted, None)
        return obs

    def _tree_for(self, sid: str, obs: Observation) -> tuple[dict[int, Any], dict[int, list[Any]]]:
        cached = self._trees.get(sid)
        if cached is not None:
            return cached
        by_index: dict[int, Any] = {}
        ctx_nodes = getattr(obs, "context_nodes", ()) or ()
        if ctx_nodes:
            for node in ctx_nodes:
                by_index[node.element_index] = node
            for el in obs.elements:
                by_index.setdefault(el.element_index, el)
        else:
            for el in obs.elements:
                by_index[el.element_index] = el
        children_by_parent: dict[int, list[Any]] = {}
        for node in by_index.values():
            pidx = node.parent_index
            if pidx is not None and pidx >= 0:
                children_by_parent.setdefault(pidx, []).append(node)
        tree = (by_index, children_by_parent)
        self._trees[sid] = tree
        return tree

    def act(self, verb: str, arguments: dict[str, Any]):
        return self._driver.act(verb, arguments)

    def element_for(self, arguments: Mapping[str, Any]):
        obs = self._seen.get(str(arguments.get("snapshot_id") or ""))
        token = arguments.get("element_token")
        if obs is None or not token:
            return None
        for el in obs.elements:
            if el.element_token == token:
                return el
        return None

    def observation_for(self, arguments: Mapping[str, Any]) -> Observation | None:
        return self._seen.get(str(arguments.get("snapshot_id") or ""))

    def dialog_labels_for(self, arguments: Mapping[str, Any]) -> tuple[str, ...]:
        """Labels of any enclosing dialog/alert ancestor (and its non-editable
        static-text descendants) for the target element in the remembered
        snapshot.

        Used only by the high-consequence safety check so clicking a generic
        'OK' / 'Yes' button inside a 'Delete account?' dialog always prompts,
        including when prompt text sits inside nested layout panels or when
        containers/labels arrive without element tokens. Refuses to read or
        descend into editable, content-named, or document/web roles.
        """
        sid = str(arguments.get("snapshot_id") or "")
        obs = self._seen.get(sid)
        token = arguments.get("element_token")
        if obs is None or not token:
            return ()
        target = self.element_for(arguments)
        if target is None:
            return ()
        by_index, children_by_parent = self._tree_for(sid, obs)
        labels: list[str] = []
        seen_ancestors: set[int] = {target.element_index}
        visited_descendants: set[int] = set()
        parent = target.parent_index
        hops = 0
        while (parent is not None and parent >= 0
               and parent not in seen_ancestors
               and hops < _MAX_DIALOG_DEPTH
               and len(labels) < _MAX_DIALOG_LABELS):
            hops += 1
            seen_ancestors.add(parent)
            node = by_index.get(parent)
            if node is None:
                break
            if _is_dialog_role(node.role):
                if node.label and not is_content_or_document_role(node.role):
                    labels.append(node.label)
                visited_descendants.add(node.element_index)
                stack = list(reversed(children_by_parent.get(node.element_index, ())))
                while (stack
                       and len(visited_descendants) < _MAX_DIALOG_DESCENDANTS
                       and len(labels) < _MAX_DIALOG_LABELS):
                    child = stack.pop()
                    cidx = child.element_index
                    if cidx in visited_descendants:
                        continue
                    visited_descendants.add(cidx)
                    crole = _norm_role(child.role)
                    if is_content_or_document_role(crole):
                        continue
                    if child.label and crole in _DIALOG_TEXT_ROLES:
                        labels.append(child.label)
                    for grand in reversed(children_by_parent.get(cidx, ())):
                        if grand.element_index not in visited_descendants:
                            stack.append(grand)
            parent = node.parent_index
        return tuple(labels)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._driver, name)


def _what(verb: str, element: Any, arguments: Mapping[str, Any]) -> str:
    """What will be acted on, in words (D16). App text capped and marked."""
    if verb == "press_key":
        return f"Press {arguments.get('key', '?')}"
    thing = cap_app_text(element.describe()) if element is not None else "an element"
    if verb in ("set_value", "type_text"):
        return f"Set the {thing} to the text below"
    if verb == "invoke_menu":
        return f"Open the menu {thing}"
    return f"Click the {thing}"


class SessionConsent:
    """The loop's ``approve`` and ``before_act`` for ONE task."""

    def __init__(self, runner: ComputerTaskRunner, task: ComputerTask,
                 binding: Binding, driver: _SeeingDriver) -> None:
        self._runner = runner
        self._task = task
        self._binding = binding
        self._driver = driver
        self._prompted: tuple[str, str] | None = None
        self.stale_approval = False
        self.limit_hit = False
        self.fence_reason = ""
        self.dispatching = False
        #: How this step's action was consented to: "binding" | "prompt" |
        #: None (then a stored grant allowed it, or nothing did).
        self.consent: str | None = None

    def begin_step(self) -> None:
        self._prompted = None
        self.stale_approval = False
        self.fence_reason = ""
        self.consent = None

    @staticmethod
    def _key(arguments: Mapping[str, Any]) -> tuple[str, str]:
        return (str(arguments.get("snapshot_id") or ""),
                str(arguments.get("element_token") or arguments.get("key") or ""))

    def _stopped(self) -> bool:
        return self._task.stop_requested

    def _private_window_reason(self, arguments: Mapping[str, Any]) -> str | None:
        obs_fn = getattr(self._driver, "observation_for", None)
        obs = obs_fn(arguments) if callable(obs_fn) else None
        app_name = getattr(obs, "app", "") if obs is not None else getattr(self._task, "app", "")
        title = getattr(obs, "window_title", "") if obs is not None else ""
        obs_url = extract_browser_url(obs) if obs is not None else ""
        names_fn = getattr(self._binding, "_app_names", None)
        app_names = names_fn() if callable(names_fn) else ()
        why = private_target_reason(
            str(app_name or ""),
            str(title or ""),
            obs_url,
            config=getattr(self._runner, "privacy", None),
            app_names=app_names,
        )
        if why == "vault":
            return "password-manager vault is in front — refused"
        if why == "private":
            return "window matches your private-app/site denylist — refused"
        return None

    def _ruled_out_reason(
        self,
        verb: str | None,
        element: Any,
        arguments: Mapping[str, Any],
        fallback_label: str = "",
    ) -> str | None:
        goal = str(getattr(self._task, "goal", "") or "")
        el_label = str(getattr(element, "label", "") or "") if element is not None else ""
        label = el_label or fallback_label
        dialog_labels_fn = getattr(self._driver, "dialog_labels_for", None)
        dlabels = dialog_labels_fn(arguments) if callable(dialog_labels_fn) else ()
        raw_path = arguments.get("path")
        menu_path = (
            tuple(str(p) for p in raw_path if isinstance(p, str))
            if isinstance(raw_path, (list, tuple))
            else ()
        )
        return ruled_out_by_goal(
            goal,
            verb=verb,
            label=label,
            key=str(arguments.get("key") or ""),
            menu_path=menu_path,
            dialog_labels=tuple(dlabels),
        )

    # ── approve: the loop's callback when the gate says APPROVE ─────────

    async def approve(self, tool_name: str, reason: str, *,
                      arguments: Mapping[str, Any]) -> bool:
        if self._stopped():
            return False
        verb = VERB_FOR_TOOL_NAME.get(tool_name)
        element = self._driver.element_for(arguments)
        if (priv := self._private_window_reason(arguments)) is not None:
            self.fence_reason = priv
            return False
        ruled = self._ruled_out_reason(verb, element, arguments)
        extent = None
        try:
            if verb is not None:
                extent, unknown = computer_extent_for(
                    tool_name, dict(arguments), schema=schema_for(verb))
                if unknown:
                    extent = None
        except Exception:  # noqa: BLE001 - anything unclear asks
            extent = None

        if (extent is not None and verb not in _ALWAYS_ASK_VERBS
                and self._binding.covers(extent, arguments)
                and not self._label_asks(element, arguments)
                and ruled is None):
            self._runner._audit_binding(tool_name, self._binding, extent)
            self.consent = "binding"
            return True

        # It has to ask. The ceiling first — past it, nothing more is asked.
        if self._task.approvals >= self._runner.limits.max_approvals:
            self.limit_hit = True
            self.fence_reason = (f"the task reached its approval ceiling "
                                 f"({self._runner.limits.max_approvals})")
            return False
        self._task.approvals += 1
        what = _what(verb or tool_name, element, arguments)
        if element is not None and high_consequence(element.label or "") is None:
            risky_dialog = self._risky_dialog_label(arguments)
            if risky_dialog:
                what = f"{what} (in dialog {cap_app_text(risky_dialog)!r})"
        if ruled is not None:
            what = f"{what} ({ruled})"
        description = f"{what} — {reason}" if reason else what
        shown = {k: arguments[k] for k in ("text", "key") if k in arguments}
        started = self._runner._clock()
        live = self._runner.live

        async def waiting(action: Any) -> None:
            if live is not None:
                await live.step(
                    self._task, status="awaiting_approval", verb=verb,
                    description=what,
                    extent=extent.value if extent is not None else "",
                    approval_request_id=action.request_id)

        result = await self._runner.channel.request_for_task(
            tool_name=tool_name, description=description, extent=extent,
            arguments=shown or None, task_id=self._task.task_id,
            session_id=self._task.session_id, chat_id=self._task.chat_id,
            on_pending=waiting)
        waited = self._runner._clock() - started
        if self._stopped():
            return False
        if result is not ApprovalResult.APPROVED:
            return False
        if waited > APPROVAL_WAIT_FLOOR_S:
            # The window may have changed while the person decided. Look
            # again and ask again rather than act on an old picture.
            self.stale_approval = True
            return False
        # Re-check live window title after approval wait so a browser tab flip
        # to a vault or private site during the prompt wait never slips through.
        # Fail closed on missing window or lookup error: mark stale_approval so
        # the loop re-observes and asks again rather than acting unverified.
        pid = arguments.get("pid")
        raw_drv = getattr(self._driver, "_driver", None)
        if isinstance(pid, int) and raw_drv is not None and callable(getattr(raw_drv, "list_windows", None)):
            try:
                live_win = await asyncio.to_thread(resolve_window, raw_drv, pid)
            except Exception:  # noqa: BLE001 - cannot verify window; look again
                self.stale_approval = True
                return False
            if live_win is None:
                self.stale_approval = True
                return False
            names_fn = getattr(self._binding, "_app_names", None)
            app_names = names_fn() if callable(names_fn) else ()
            why_now = private_target_reason(
                getattr(live_win, "app_name", "") or self._task.app,
                getattr(live_win, "title", "") or "",
                config=getattr(self._runner, "privacy", None),
                app_names=app_names,
            )
            if why_now is not None:
                self.fence_reason = (
                    "password-manager vault is in front — refused"
                    if why_now == "vault"
                    else "window matches your private-app/site denylist — refused"
                )
                return False
        self._prompted = self._key(arguments)
        self.consent = "prompt"
        return True

    def _risky_dialog_label(self,
                            arguments: Mapping[str, Any] | None) -> str | None:
        if arguments is None:
            return None
        dialog_labels_fn = getattr(self._driver, "dialog_labels_for", None)
        if not callable(dialog_labels_fn):
            return None
        for dlabel in dialog_labels_fn(arguments):
            if high_consequence(dlabel) is not None:
                return dlabel
        return None

    def _label_asks(self, element: Any,
                    arguments: Mapping[str, Any] | None = None) -> bool:
        if element is None:
            # Fail closed when an element-targeted action cannot be resolved
            # against the remembered observation (missing/mismatched snapshot
            # or unknown element_token). Tokenless actions (e.g. Tab/Escape)
            # carry no element_token and follow binding rules.
            return bool(arguments and arguments.get("element_token"))
        if _norm_role(element.role) in _MENU_ROLES:
            return True
        if high_consequence(element.label or "") is not None:
            return True
        return self._risky_dialog_label(arguments) is not None

    # ── before_act: the synchronous fence, no await before the dispatch ──

    def before_act(self, candidate: Any, extent: Any, decision: Any) -> bool:
        if self._stopped():
            self.fence_reason = "stopped"
            return False
        arguments = candidate.arguments
        prompted = self._prompted == self._key(arguments)
        verb = VERB_FOR_TOOL_NAME.get(candidate.tool_name, "")
        label = str(candidate.target_description or "")
        element = self._driver.element_for(arguments)
        if (priv := self._private_window_reason(arguments)) is not None:
            self.fence_reason = priv
            return False
        if not prompted:
            if (ruled := self._ruled_out_reason(verb, element, arguments, label)) is not None:
                self.fence_reason = (
                    f"{ruled}, and a remembered grant cannot ask "
                    f"— refused rather than let through"
                )
                return False
            if verb in _ALWAYS_ASK_VERBS:
                self.fence_reason = (f"{verb} always asks, and nothing asked "
                                     f"— refused")
                return False
            if verb == "press_key" and str(arguments.get("key", "")).lower() \
                    not in BINDING_KEYS:
                self.fence_reason = (f"pressing {arguments.get('key')} always "
                                     f"asks, and a remembered grant cannot ask "
                                     f"— refused rather than let through")
                return False
            if self._label_asks(element, arguments) or high_consequence(label):
                self.fence_reason = (
                    f"{cap_app_text(label)} always asks, and a remembered "
                    f"grant cannot ask — refused rather than let through")
                return False
        self.dispatching = True
        return True


def _refuse_while_paused() -> None:
    from prometheus.engine import pause as _pause

    if _pause.current() is not None:
        raise AgentPaused("Prometheus is paused. Nothing new starts until it is resumed.")


class ComputerTaskRunner:
    """Every surface's door into a desktop task. See the module docstring."""

    def __init__(
        self,
        *,
        integration: Any,
        gate: Any,
        channel: Any,
        people: PersonCheck,
        limits: TaskLimits | None = None,
        aliases: Mapping[str, list[str]] | None = None,
        privacy: PrivacyConfig | None = None,
        chooser_factory: Callable[[], Any] | None = None,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
        heartbeat_s: float = 60.0,
        skip_preconditions: bool = False,
    ) -> None:
        self.integration = integration
        self.gate = gate
        self.channel = channel
        self.people = people
        self.limits = limits or TaskLimits()
        self.aliases = dict(aliases or {})
        self.privacy = privacy or PrivacyConfig()
        self._chooser_factory = chooser_factory or RuleChooser
        self._clock = clock
        self._wall = wall
        self._heartbeat_s = heartbeat_s
        self._skip_preconditions = skip_preconditions
        self._bindings: dict[str, Binding] = {}
        self._tasks: dict[str, ComputerTask] = {}
        #: Telegram's pending "which app?" questions (see gateway.commands).
        self.proposals: dict[tuple[str, str], Any] = {}
        #: The cockpit's action log (computer.livestream), or None.
        self.live: Any = None
        #: Fire-and-forget work (a stop's prompt denials). Held here because
        #: the event loop keeps only a WEAK reference to a task: one nobody
        #: holds can be collected before it runs.
        self._background: set[asyncio.Task] = set()

    # ── health and discovery ────────────────────────────────────────────

    async def _driver(self) -> Any:
        """A forced probe, then the bound driver — or a refusal naming why."""
        if not getattr(self.integration, "enabled", False):
            raise ComputerUseOff("Computer use is off on this daemon.")
        await self.integration.probe(force=True)
        driver = self.integration.driver()
        if driver is None:
            raise IntegrationDown(
                f"The desktop driver is not ready "
                f"({getattr(self.integration, 'state', 'unknown')}) — "
                f"see /computer status.")
        return driver

    def _target(self) -> str:
        name = self.integration.local_target()
        if not name:
            raise IntegrationDown("No local target is declared.")
        return str(name)

    async def _discover(self, driver: Any) -> tuple[list[AppRecord], list[WindowRecord]]:
        apps = await asyncio.to_thread(driver.list_apps)
        windows = await asyncio.to_thread(driver.list_windows, None, True)
        return list(apps), list(windows)

    def _filter_private_discovery(
        self, apps: list[AppRecord], windows: list[WindowRecord],
    ) -> tuple[list[AppRecord], list[WindowRecord]]:
        kept_apps: list[AppRecord] = []
        blocked_pids: set[int] = set()
        for app_rec in apps:
            names = [app_rec.name]
            if app_rec.bundle_id:
                names.append(app_rec.bundle_id)
            if app_rec.launch_path:
                names.append(os.path.basename(app_rec.launch_path))
            if private_target_reason(
                app_rec.name, config=self.privacy, app_names=names
            ) is not None:
                blocked_pids.add(app_rec.pid)
                continue
            kept_apps.append(app_rec)
        kept_windows = [
            w for w in windows
            if w.pid not in blocked_pids
            and private_target_reason(
                getattr(w, "app_name", "") or "",
                getattr(w, "title", "") or "",
                config=self.privacy,
            ) is None
        ]
        return kept_apps, kept_windows

    def _safe_options(self, options: list[str], apps: list[AppRecord], windows: list[WindowRecord]) -> list[str]:
        safe_apps, safe_wins = self._filter_private_discovery(apps, windows)
        safe_names = set(resolve_app("", safe_apps, safe_wins, self.aliases).options)
        return [
            opt for opt in options
            if opt in safe_names and private_target_reason(opt, config=self.privacy) is None
        ]

    async def app_names(self) -> list[str]:
        """Running apps with an on-screen window — names only (private/vault apps excluded)."""
        driver = await self._driver()
        apps, windows = await self._discover(driver)
        apps, windows = self._filter_private_discovery(apps, windows)
        res = resolve_app("", apps, windows, self.aliases)
        return list(res.options)

    async def _resolve(self, phrase: str | None):
        driver = await self._driver()
        apps, windows = await self._discover(driver)
        if phrase:
            res = resolve_app(phrase, apps, windows, self.aliases)
            if res.status != RESOLVED:
                res = replace(res, options=self._safe_options(list(res.options), apps, windows))
            return res
        # No app named: the one running app with a window is the proposal;
        # several (or none) is a question. Never propose a vault/private app.
        apps, windows = self._filter_private_discovery(apps, windows)
        res = resolve_app("", apps, windows, self.aliases)
        if len(res.options) == 1:
            return resolve_app(res.options[0], apps, windows, self.aliases)
        return res

    async def propose(self, phrase: str | None) -> tuple[str | None, list[str]]:
        """(the app a phrase resolves to, or None; the names to choose from)."""
        res = await self._resolve(phrase)
        if res.status == RESOLVED and res.app is not None:
            identity = AppIdentity.of(res.app, res.window)
            why_private = private_target_reason(
                res.app.name,
                getattr(res.window, "title", "") if res.window is not None else "",
                config=self.privacy,
                app_names=identity.names,
            )
            if why_private == "vault":
                raise PrivateTargetRefused(
                    "Password managers and vaults cannot be bound to computer use."
                )
            if why_private == "private":
                raise PrivateTargetRefused(
                    "This app or window is on your computer_use.privacy denylist."
                )
            return res.app.name, [res.app.name]
        return None, list(res.options)

    # ── the binding (the consent) ───────────────────────────────────────

    def _guard(self, by: Approver) -> None:
        if in_tool_execution():
            raise InToolContext(
                "A desktop task cannot be started or consented to from "
                "inside a tool call — only a person may.")
        self.people.require(by)

    async def bind(self, session_id: str, app: str, *, scope: str,
                   by: Approver, surface: str) -> Binding:
        """A person picked ``app`` for ``session_id``. That IS the consent."""
        self._guard(by)
        self.people.refuse_held_session(session_id)
        if scope not in (SCOPE_SESSION, SCOPE_TASK):
            raise ValueError(f"scope must be {SCOPE_SESSION!r} or {SCOPE_TASK!r}")
        res = await self._resolve(app)
        if res.status != RESOLVED or res.app is None:
            raise NeedsConsent(res.question or "Pick an app that is running.",
                               options=res.options)
        identity = AppIdentity.of(res.app, res.window)
        why_private = private_target_reason(
            res.app.name,
            getattr(res.window, "title", "") if res.window is not None else "",
            config=self.privacy,
            app_names=identity.names,
        )
        if why_private == "vault":
            raise PrivateTargetRefused(
                "Password managers and vaults cannot be bound to computer use."
            )
        if why_private == "private":
            raise PrivateTargetRefused(
                "This app or window is on your computer_use.privacy denylist."
            )
        target = self._target()
        now = self._wall()
        binding = Binding(
            binding_id=uuid.uuid4().hex[:8], session_id=session_id,
            target=target, app=res.app.name, scope=scope,
            set_by={"surface": surface, "by": by.label},
            created_at=now, expires_at=now + MAX_BINDING_SECONDS,
            identity=identity)
        self._bindings[session_id] = binding
        self._audit_note(by, f"computer binding {binding.binding_id} on: "
                             f"{binding.app} ({scope}) for {session_id}")
        if self.live is not None:
            await self.live.binding(binding, "on")
        return binding

    def binding_for(self, session_id: str) -> Binding | None:
        binding = self._bindings.get(session_id)
        if binding is not None and binding.expired(self._wall()):
            self._bindings.pop(session_id, None)
            if self.live is not None:
                self._spawn(self.live.binding_off(session_id, reason="expired"))
            return None
        return binding

    def unbind(self, session_id: str) -> bool:
        binding = self._bindings.pop(session_id, None)
        if binding is None:
            # Nothing held here, but a client may still show a pick (one from
            # before a restart): say "off" so it can pick again.
            if self.live is not None:
                self._spawn(self.live.binding_off(session_id, reason="cleared"))
            return False
        if self.live is not None:
            self._spawn(self.live.binding(binding, "off"))
        return True

    # ── tasks ───────────────────────────────────────────────────────────

    async def start(
        self,
        inp: ComputerTaskInput,
        *,
        session_id: str,
        surface: str,
        by: Approver,
        notify: Callable[[str], Awaitable[Any]] | None = None,
        chat_id: int | None = None,
    ) -> ComputerTask:
        """Start a task. Returns at once; the task runs in the background."""
        self._guard(by)
        self.people.refuse_held_session(session_id)
        # Pause everything (engine/pause.py): no new desktop task from any door (Telegram's /computer yes included).
        _refuse_while_paused()
        driver = await self._driver()
        target = inp.target or self._target()
        binding = self.binding_for(session_id)
        if binding is None or (inp.app and not _same(inp.app, binding.app,
                                                     self.aliases)):
            name, options = await self.propose(inp.app)
            raise NeedsConsent(
                "Pick the app this task may use — the pick is the consent.",
                options=options,
                sentence=binding_sentence(name or "<the app you pick>", target,
                                          SCOPE_TASK if surface == "telegram"
                                          else SCOPE_SESSION),
                app=name)
        if binding.task_id is not None and binding.task_id in self._tasks \
                and self._tasks[binding.task_id].status == "running":
            raise TaskBusy("A desktop task is already running in this session.")
        for other in self._tasks.values():
            if other.status == "running" and other.target == binding.target:
                raise TaskBusy(
                    f"Desktop task {other.task_id} is already running on "
                    f"{other.target} — one at a time. /computer stop first.")
        apps, windows = await self._discover(driver)
        res = resolve_app(binding.app, apps, windows, self.aliases)
        if res.status != RESOLVED or res.app is None:
            raise NeedsConsent(
                res.question or f"{binding.app} is not on screen.",
                options=self._safe_options(list(res.options), apps, windows),
            )
        start_identity = AppIdentity.of(res.app, res.window)
        why_private = private_target_reason(
            res.app.name,
            getattr(res.window, "title", "") if res.window is not None else "",
            config=self.privacy,
            app_names=start_identity.names,
        )
        if why_private == "vault":
            raise PrivateTargetRefused(
                "Password managers and vaults cannot be controlled by computer use."
            )
        if why_private == "private":
            raise PrivateTargetRefused(
                "The active window matches your computer_use.privacy denylist."
            )
        # Again after the last await: a pause that landed during the awaits above found nothing to stop, and
        # nothing yields between here and the task being listed, where the pause's sweep will find it.
        _refuse_while_paused()
        task = ComputerTask(
            task_id=uuid.uuid4().hex[:8], session_id=session_id,
            goal=inp.goal, app=binding.app, target=binding.target,
            surface=surface, started_by=by, text=inp.text, chat_id=chat_id)
        if binding.scope == SCOPE_TASK:
            binding.task_id = task.task_id
        self._tasks[task.task_id] = task
        self._audit_note(by, f"computer task {task.task_id} started in "
                             f"{task.app} for {session_id} ({surface})")
        chooser = self._chooser_factory()
        if self.live is not None:
            await self.live.task_started(
                task, limits=self.limits,
                chooser=str(getattr(chooser, "name", "rule")))
        task._handle = asyncio.create_task(
            self._run(task, driver, binding, res.app.pid, notify, chooser,
                      identity=AppIdentity.of(res.app, res.window)),
            name=f"computer-task-{task.task_id}")
        return task

    def get(self, task_id: str) -> ComputerTask | None:
        return self._tasks.get(task_id)

    def tasks(self, session_id: str | None = None) -> list[ComputerTask]:
        return [t for t in self._tasks.values()
                if session_id is None or t.session_id == session_id]

    def running(self) -> list[ComputerTask]:
        return [t for t in self._tasks.values() if t.status == "running"]

    async def wait(self, task_id: str, timeout: float | None = None) -> ComputerTask:
        task = self._tasks[task_id]
        if task._handle is not None:
            await asyncio.wait_for(asyncio.shield(task._handle), timeout)
        return task

    # ── stop: never refused ─────────────────────────────────────────────

    def stop(self, task_id: str) -> bool:
        """Ask a task to stop. Never refused to any caller: it can only end
        something. True if a running task was told."""
        task = self._tasks.get(task_id)
        if task is None or task.status != "running":
            return False
        task.stop_requested = True
        self._spawn(self.channel.deny_task(task_id,
                                           by=in_process("computer-stop")))
        return True

    def _spawn(self, coro: Any) -> None:
        loop = _running_loop()
        if loop is None:
            coro.close()
            return
        job = loop.create_task(coro)
        self._background.add(job)
        job.add_done_callback(self._background.discard)

    def stop_session(self, session_id: str) -> bool:
        """Stop every running task in a chat session (the chat Stop)."""
        hit = False
        for task in list(self._tasks.values()):
            if task.session_id == session_id and task.status == "running":
                hit = self.stop(task.task_id) or hit
        return hit

    # ── the run ─────────────────────────────────────────────────────────

    async def _run(self, task: ComputerTask, driver: Any, binding: Binding,
                   pid: int, notify, chooser: Any = None, *,
                   identity: AppIdentity | None = None) -> None:
        seeing = _SeeingDriver(driver)
        consent = SessionConsent(self, task, binding, seeing)
        picker = _StopAwareChooser(chooser or self._chooser_factory(), task)
        loop = ComputerUseLoop(
            seeing, picker,
            self.gate, approve=consent.approve, origin="user",
            skip_preconditions=self._skip_preconditions,
            before_act=consent.before_act)
        beat = (asyncio.create_task(self._heartbeat(task, notify))
                if notify is not None else None)
        started = self._clock()
        history: list[str] = []
        reobserve = 0
        outcome, reason = "failed", ""
        # #668: a goal that names one action ("press tab", "click save") is
        # done once THAT action runs. Without this the loop had no notion of a
        # finished goal and repeated the step to max_steps. "Met" means the
        # action ran, not that its effect was verified.
        single_action = is_single_action_goal(task.goal)
        goal_kind = goal_kind_and_words(task.goal)[0]
        named_key = goal_key(task.goal)
        try:
            while True:
                if task.stop_requested:
                    outcome, reason = "stopped", "stopped by a person"
                    break
                if task.steps >= self.limits.max_steps:
                    outcome, reason = "limit", (f"reached the step ceiling "
                                                f"({self.limits.max_steps})")
                    break
                if self._clock() - started > self.limits.max_seconds:
                    outcome, reason = "limit", (f"reached the time ceiling "
                                                f"({self.limits.max_seconds}s)")
                    break
                window = await asyncio.to_thread(resolve_window, driver, pid)
                if window is None:
                    outcome, reason = "failed", ("the app's window is gone — "
                                                 "nothing else is used instead")
                    break
                win_private = private_target_reason(
                    getattr(window, "app_name", "") or task.app,
                    getattr(window, "title", "") or "",
                    config=self.privacy,
                    app_names=(*binding._app_names(), task.app),
                )
                if win_private is not None:
                    outcome = "refused"
                    reason = (
                        "password-manager vault is in front — refused"
                        if win_private == "vault"
                        else "window matches your private-app/site denylist — refused"
                    )
                    break
                consent.begin_step()
                consent.dispatching = False
                step_started = self._clock()
                result = await loop.step(
                    task.goal, task.target, task.app, pid, window.window_id,
                    text_to_type=task.text, history=history,
                    identity=identity)
                after_stop = (result.status == "executed"
                              and task.stop_requested)
                if self.live is not None:
                    # PR 6b: the thumbnail capture. It happens AFTER the step
                    # executed and its verification is done — never for a
                    # refused or abstained step, never while an approval is
                    # pending, never for the call in flight at a stop (whose
                    # outcome is unknown and whose owner asked us to stop).
                    #
                    # The pre-capture decision lives in livestream.thumbnail_plan
                    # (one tested place), which asks viewer_count FIRST so a
                    # task nobody is watching never captures at all — the
                    # picture exists only to be watched.
                    capture = None
                    capture_app_names: tuple[str, ...] = ()
                    thumb_skip: str | None = None
                    plan, plan_reason = self._thumb_plan(
                        task.session_id, status=result.status,
                        after_stop=after_stop)
                    if plan == THUMB_CAPTURE:
                        capture_app_names = tuple(binding._app_names())
                        capture = await self._capture(
                            driver, task, binding, pid, window.window_id)
                        if capture is None:
                            # The driver call failed. capture_failed is the
                            # honest reason — a picture we could not take is
                            # not a picture we decided against for its content.
                            thumb_skip = "capture_failed"
                    elif plan == THUMB_SKIP:
                        thumb_skip = plan_reason
                    await self._log_step(task, result, consent, picker,
                                         after_stop=after_stop,
                                         started=step_started,
                                         capture=capture,
                                         capture_app_names=capture_app_names,
                                         thumbnail_skip=thumb_skip)
                if result.status == "executed":
                    task.steps += 1
                    history = list(result.history)
                    reobserve = 0
                    if after_stop:
                        task.in_flight_at_stop = True
                    elif single_action and _ran_the_goals_action(
                            result.candidate, goal_kind, named_key):
                        outcome, reason = "done", "the goal's one action ran"
                        break
                    continue
                if result.status == "reobserve":
                    reobserve += 1
                    if reobserve >= self.limits.max_reobserve:
                        outcome, reason = "limit", "looked again too many times"
                        break
                    continue
                if result.status == "abstained":
                    if task.stop_requested:
                        outcome, reason = "stopped", "stopped by a person"
                        break
                    outcome = "done" if task.steps else "abstained"
                    reason = ("nothing more serves the goal" if task.steps
                              else "nothing in the window serves the goal")
                    break
                if result.status == "refused":
                    if task.stop_requested:
                        outcome, reason = "stopped", "stopped by a person"
                        break
                    if consent.limit_hit:
                        outcome, reason = "limit", consent.fence_reason
                        break
                    if consent.stale_approval:
                        continue
                    outcome = "refused"
                    reason = consent.fence_reason or result.reason
                    break
                outcome, reason = "failed", result.reason or result.status
                break
        except asyncio.CancelledError:
            outcome, reason = "stopped", "the daemon cancelled the task"
            raise
        except Exception as exc:  # noqa: BLE001 - a task ends, the daemon does not
            logger.warning("computer task %s failed", task.task_id, exc_info=True)
            outcome, reason = "failed", f"{exc.__class__.__name__}: {exc}"
        finally:
            if beat is not None:
                beat.cancel()
            task.status = "ended"
            task.outcome = outcome
            task.reason = reason
            task.ended_at = self._wall()
            if binding.scope == SCOPE_TASK and \
                    self._bindings.get(task.session_id) is binding:
                self._bindings.pop(task.session_id, None)
            try:
                await self.channel.deny_task(task.task_id,
                                             by=in_process("computer-task-end"))
            except Exception:  # noqa: BLE001
                logger.debug("deny_task at task end failed", exc_info=True)
            self._audit_note(task.started_by,
                             f"computer task {task.task_id} ended: {outcome} "
                             f"({task.steps} steps, {task.approvals} approvals)")
            if self.live is not None:
                try:
                    await self.live.task_ended(task, summary=end_message(task))
                    if binding.scope == SCOPE_TASK:
                        await self.live.binding(binding, "off")
                except Exception:  # noqa: BLE001 - the log never ends a task
                    logger.debug("action log at task end failed", exc_info=True)
            if notify is not None:
                await _quiet(notify, end_message(task))

    async def _log_step(self, task: ComputerTask, result: Any,
                        consent: SessionConsent, picker: _StopAwareChooser,
                        *, after_stop: bool, started: float,
                        capture: Any = None,
                        capture_app_names: Any = (),
                        thumbnail_skip: str | None = None) -> None:
        candidate = result.candidate
        verb = (VERB_FOR_TOOL_NAME.get(candidate.tool_name)
                if candidate is not None else None)
        how = consent.consent
        if how is None and result.status == "executed":
            how = "grant"  # the gate allowed it from a remembered grant
        status = "in_flight_at_stop" if after_stop else result.status
        try:
            await self.live.step(
                task, status=status, verb=verb,
                description=candidate.description if candidate else None,
                extent=result.extent, consent=how,
                chooser=picker.last_view(),
                verified=result.verified, after_stop=after_stop,
                candidates_offered=result.candidates_offered,
                duration_ms=int((self._clock() - started) * 1000),
                reason=consent.fence_reason or result.reason,
                capture=capture, capture_app_names=capture_app_names,
                thumbnail_skip=thumbnail_skip, privacy=self.privacy)
        except Exception:  # noqa: BLE001 - the log never ends a task
            logger.debug("action log step failed", exc_info=True)

    def _thumb_plan(self, session_id: str, *, status: str,
                    after_stop: bool) -> tuple[str, str | None]:
        """The pre-capture decision, asked of the action log.

        Falls back to NONE (no thumbnail applies) when the log is not wired or
        is an older object with no plan method — a missing sink must never
        crash a desktop task, and "no picture" is the safe answer.
        """
        live = self.live
        if live is None:
            return THUMB_NONE, None
        fn = getattr(live, "thumbnail_plan", None)
        if fn is None:
            return THUMB_NONE, None
        try:
            plan, reason = fn(session_id, status=status, after_stop=after_stop)
            return plan, reason
        except Exception:  # noqa: BLE001 - fail closed: no capture
            logger.debug("thumbnail plan failed", exc_info=True)
            return THUMB_NONE, None

    async def _capture(self, driver: Any, task: ComputerTask, binding: Binding,
                       pid: int, window_id: int) -> Any:
        """One window-scoped capture, or None if the driver could not take it.

        Off the event loop: the driver call is blocking I/O, and the whole
        task runner is async. A failure is None, never an exception — a
        thumbnail must not be able to end a desktop task.
        """
        try:
            return await asyncio.to_thread(
                driver.capture, task.target, binding.app, pid, window_id,
                max_dimension=self._thumb_max_dimension())
        except Exception:  # noqa: BLE001 - the picture never ends a task
            logger.debug("thumbnail capture failed", exc_info=True)
            return None

    def _thumb_max_dimension(self) -> int:
        cfg = getattr(self.live, "_thumb_config", None)
        dim = getattr(cfg, "max_dimension", None)
        return dim if isinstance(dim, int) and dim > 0 else 480

    async def _heartbeat(self, task: ComputerTask, notify) -> None:
        while True:
            await asyncio.sleep(self._heartbeat_s)
            if task.status != "running":
                return
            await _quiet(notify, (
                f"Still running desktop task {task.task_id}: "
                f"{_n(task.steps, 'step')}, {_n(task.approvals, 'approval')} "
                f"so far. /computer stop to stop it."))

    # ── audit ───────────────────────────────────────────────────────────

    def _audit_binding(self, tool_name: str, binding: Binding, extent: Any) -> None:
        from prometheus.permissions.audit import AuditDecision

        audit = getattr(self.gate, "_audit", None)
        if audit is None:
            return
        try:
            audit.log(
                tool_name=tool_name, decision=AuditDecision.CONFIRM_APPROVED,
                trust_level=getattr(self.gate, "_mode_trust_level", lambda: 0)(),
                reason=(f"confirm_approved: binding {binding.binding_id} "
                        f"({extent.value})"),
                tool_input=None, user_id=binding.set_by.get("by"))
        except Exception:  # noqa: BLE001
            logger.debug("binding audit write failed", exc_info=True)

    def _audit_note(self, by: Approver, text: str) -> None:
        from prometheus.permissions.audit import AuditDecision

        audit = getattr(self.gate, "_audit", None)
        if audit is None:
            return
        try:
            audit.log(tool_name="computer_task", decision=AuditDecision.ALLOW,
                      trust_level=0, reason=text, tool_input=None,
                      user_id=by.label)
        except Exception:  # noqa: BLE001
            logger.debug("computer task audit write failed", exc_info=True)

    # ── status ──────────────────────────────────────────────────────────

    def status_text(self) -> str:
        snap = {}
        try:
            snap = self.integration.snapshot()
        except Exception:  # noqa: BLE001
            pass
        # ⚠ THE CACHE, AND ITS AGE. A status read never probes, so the answer
        # can be minutes old; it says so. A task does not read this — `_driver`
        # forces a fresh probe before anything starts.
        lines = [f"Computer use: on — driver {snap.get('state', 'unknown')}"
                 + (f" (cua-driver {snap['version']})" if snap.get("version") else "")
                 + f", {_checked(snap.get('checked_at'), self._wall())}"]
        for check in snap.get("checks") or []:
            if check.get("state") != "ok":
                lines.append(f"  {check.get('name')}: {check.get('state')} — "
                             f"{check.get('detail')}")
        running = self.running()
        if running:
            for t in running:
                lines.append(f"Running: {t.task_id} in {t.app} — "
                             f"{_n(t.steps, 'step')}, {_n(t.approvals, 'approval')}")
        else:
            lines.append("No desktop task is running.")
        return "\n".join(lines)


class _StopAwareChooser:
    """Wraps the chooser: once a stop is requested, it answers ``abstain``
    (design §5.1.7 — the chooser wrapper is one of the stop checks)."""

    def __init__(self, chooser: Any, task: ComputerTask) -> None:
        self._chooser = chooser
        self._task = task
        self.name = getattr(chooser, "name", "rule")
        self._last: Any = None

    def choose(self, request):
        from prometheus.computer.types import CANDIDATE_ABSTAIN, Choice

        if self._task.stop_requested:
            return Choice(CANDIDATE_ABSTAIN, source=self.name)
        choice = self._chooser.choose(request)
        self._last = choice
        if self._task.stop_requested:
            return Choice(CANDIDATE_ABSTAIN, source=self.name)
        return choice

    def last_view(self) -> dict[str, Any]:
        """Who picked, how sure, and why — never the table it picked from."""
        choice = self._last
        return {
            "name": self.name,
            "confidence": getattr(choice, "confidence", None),
            "reason": getattr(choice, "reason", None),
        }


def end_message(task: ComputerTask) -> str:
    """The last milestone — counts only (W5), and only runner-authored words:
    never an element's label, never the typed text."""
    words = {
        "done": "finished",
        "abstained": "found nothing to do",
        "stopped": "stopped",
        "refused": "ended: a step was refused",
        "failed": "ended: it could not continue",
        "limit": "ended: it reached a limit",
    }.get(task.outcome or "", f"ended ({task.outcome})")
    tail = (" One action was in flight at the stop and may have landed."
            if task.in_flight_at_stop else "")
    return (f"Desktop task {task.task_id} {words} — "
            f"{_n(task.steps, 'step')}, {_n(task.approvals, 'approval')}.{tail}")


def _n(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _checked(checked_at: Any, now: float) -> str:
    """How old the cached probe is: "checked 4m ago", or "not checked yet"."""
    if not checked_at:
        return "not checked yet"
    try:
        at = _dt.datetime.fromisoformat(str(checked_at)).timestamp()
    except ValueError:
        return f"checked at {checked_at}"
    age = max(0, int(now - at))
    for unit, seconds in (("d", 86400), ("h", 3600), ("m", 60)):
        if age >= seconds:
            return f"checked {age // seconds}{unit} ago"
    return f"checked {age}s ago"


def _same(a: str, b: str, aliases: Mapping[str, Any]) -> bool:
    if normalise_term(a) == normalise_term(b):
        return True
    for name in aliases.get(a.strip().lower(), []) or []:
        if normalise_term(name) == normalise_term(b):
            return True
    return False


async def _quiet(notify, text: str) -> None:
    try:
        await notify(text)
    except Exception:  # noqa: BLE001 - a lost milestone never ends a task
        logger.warning("computer task milestone not delivered", exc_info=True)


def _running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None
