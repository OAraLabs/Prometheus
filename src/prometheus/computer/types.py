"""Observation and candidate types — the structured facts the gate rules on.

THE POINT OF THE CANDIDATE TABLE
---------------------------------
In the jev-use shape (Cua RFC #3931), the CLIENT builds complete bounded
driver actions and the decision model selects only an ID. Prometheus therefore
knows exactly what an action is *before* it executes, in a form it constructed
itself — which is the difference that lets consent work here at all.

Registering a driver's tools as raw MCP tools does not have this property: the
adapter's input model is ``extra="allow"`` with no fields, so the gate reads an
empty schema and every argument is invisible to it (measured:
``gate_path_for("mcp__fs__write_file", {"path": "~/.ssh/id_rsa"})`` →
``(None, None)``). A candidate is the opposite — a typed object whose schema
we wrote.

STALENESS IS A FIRST-CLASS FIELD, NOT A CONVENTION
---------------------------------------------------
Cua binds element handles to a snapshot: a new ``get_window_state`` on the
same window invalidates every earlier token, and the driver returns an
explicit stale error. That is a real fail-closed property and the reason this
module carries ``snapshot_id`` on BOTH the observation and every candidate
built from it. A candidate whose snapshot no longer matches the live one is
refused HERE, before the gate and before the driver — three independent
refusals, because the one that survives a refactor is the one that matters.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: Reserved candidate IDs the chooser may return instead of an action.
#: They are not actions and must never be executed — ``reobserve`` asks for a
#: fresh snapshot, ``abstain`` ends the turn. Cua's own recipe reserves the
#: same two; keeping the spelling identical means a chooser written against
#: either reads correctly here.
CANDIDATE_REOBSERVE = "reobserve"
CANDIDATE_ABSTAIN = "abstain"
RESERVED_CANDIDATE_IDS: frozenset[str] = frozenset(
    {CANDIDATE_REOBSERVE, CANDIDATE_ABSTAIN}
)


#: Roles whose accessible NAME can be the text they hold. GTK4 names a text
#: view by its contents (GNOME Text Editor's document arrived as
#: "text box 'Rig note: water the plants…'"), so describing one by its label
#: put a document's text — including text a person typed in an earlier task —
#: into the chooser's view, the approval prompt, the persisted action log and
#: every Beacon. These are described by their role alone.
CONTENT_NAMED_ROLES: frozenset[str] = frozenset({
    "text box", "document text", "paragraph",
})

#: Editable or document/web roles whose accessible labels may carry arbitrary
#: user/page content and must never be collected or descended into when
#: scanning an enclosing dialog for confirmation prompt text.
_DIALOG_SKIP_ROLES: frozenset[str] = CONTENT_NAMED_ROLES | frozenset({
    "text", "entry", "password text", "embedded", "web area", "terminal",
})


def is_content_or_document_role(role: str) -> bool:
    """True for editable, content-named, or document/web container roles."""
    norm = str(role or "").strip().lower()
    return norm in _DIALOG_SKIP_ROLES or "document" in norm


@dataclass(frozen=True)
class ContextNode:
    """Minimal structural node from a window walk, tokenless nodes included.

    ``Observation.elements`` holds only addressable (token-bearing) nodes, so a
    tokenless enclosing dialog, intermediate layout container, or static prompt
    label would otherwise be missing from parent chains. ``label`` is cleared
    for content-named, editable, and document roles so document text is never
    retained here.
    """

    element_index: int
    role: str
    label: str = ""
    parent_index: int | None = None


@dataclass(frozen=True)
class Element:
    """One accessible element from a window snapshot."""

    element_index: int
    #: Opaque per-snapshot handle. Dies with the snapshot — see the module
    #: docstring. Never used as a consent term for that reason.
    element_token: str
    role: str
    label: str = ""
    value: str | None = None
    actions: tuple[str, ...] = ()
    #: ⚠ NOT REPORTED BY THE DRIVER. cua-driver 0.28.2's ``WindowElement`` has
    #: no such field, so the adapter never sets it; only fixtures do. Type
    #: candidates fall back on the role (``candidates._EDITABLE_ROLES``).
    editable: bool = False
    #: As the driver reports them (``WindowElement``). None means the driver
    #: did not say — never "false".
    enabled: bool | None = None
    selected: bool | None = None
    #: The element sits inside a web page. The signal the ``site`` consent
    #: term needs (computer-use v1.1 §5.4); carried here, not yet ruled on.
    in_web_content: bool | None = None
    parent_index: int | None = None
    #: Optional logical screen bounds ``(x, y, width, height)`` when the driver
    #: reports semantic geometry (e.g. NOCA ``computer_controller``). Never
    #: exposed to the chooser (``Candidate.chooser_view`` stays id+description).
    bounds: tuple[int, int, int, int] | None = None

    def describe(self) -> str:
        """How this element reads to a human — and to the chooser.

        Role first, then label: a chooser scanning ten candidates is looking
        for "the button" or "the text field" before it is looking for a name.
        """
        if str(self.role or "").strip().lower() in CONTENT_NAMED_ROLES:
            return self.role.strip()
        label = f" {self.label!r}" if self.label else ""
        return f"{self.role}{label}".strip()


@dataclass(frozen=True)
class Observation:
    """One window snapshot: the facts a candidate table is built from.

    ``target`` rides on the observation rather than being passed alongside it
    so that every candidate built from a snapshot inherits the machine the
    snapshot came FROM. Threading it separately would make it possible — via
    one wrong argument — to build an action for machine B out of machine A's
    element tokens, which the gate would then rule on as B.
    """

    target: str
    app: str
    pid: int
    window_id: int
    snapshot_id: str
    elements: tuple[Element, ...] = ()
    #: Optional window title reported by the driver (used only for the local
    #: vault / private-site privacy floor, never exposed to choosers or logs).
    window_title: str = ""
    #: Set when the observation could not be trusted (no display, empty tree,
    #: a degraded walk, a stale session). An observation carrying this must
    #: NOT be built into candidates — see ``candidates.build_candidates``.
    unusable_reason: str | None = None
    #: The driver's OWN report on this snapshot (``WindowStateOutput``). They
    #: were dropped, so a truncated or degraded tree read as a complete one —
    #: the "shaped like success" failure this module exists to refuse.
    #:
    #: ``degraded`` makes the observation unusable. ``truncated`` does not: a
    #: big app truncates at the adapter's element cap and must still work,
    #: but nothing may treat a truncated tree as the whole window.
    #: ``elements_complete`` is carried and NOT relied on: 0.28.2 hard-codes
    #: it false on Linux.
    degraded: bool = False
    degraded_reason: str | None = None
    truncated: bool = False
    truncation_reason: str | None = None
    elements_complete: bool | None = None
    total_element_count: int | None = None
    returned_element_count: int | None = None
    #: True when ANY node of the walk — tokenless ones included — is flagged
    #: ``in_web_content`` or has a document-family role (role contains
    #: "document", or is "embedded"). ``elements`` holds only ADDRESSABLE
    #: nodes, so a tokenless document node would otherwise be invisible to
    #: anything asking "is there web content in this window?" — the question
    #: the ``site`` consent term turns on (computer-use v1.1 §5.4). None means
    #: the driver returned no nodes to judge by: no evidence either way.
    web_content_seen: bool | None = None
    #: Minimal structural snapshot of the whole walk (tokenless nodes included)
    #: so consent can trace enclosing dialog/alert ancestors and nested prompt
    #: labels even when containers or labels lack element tokens.
    context_nodes: tuple[ContextNode, ...] = ()

    def element_by_index(self, index: int) -> Element | None:
        for el in self.elements:
            if el.element_index == index:
                return el
        return None


@dataclass(frozen=True)
class WindowCapture:
    """One window-scoped snapshot WITH its pixels (computer-use v1.1 PR 6b).

    The same fields the password and completeness checks already read on an
    :class:`Observation`, plus the image — one call, so the checks and the
    picture describe the same moment. It is NOT an Observation: nothing may
    build candidates from it, because a capture is for a person to look at and
    must never feed a decision.

    ``image_*`` are None when the driver returned no usable inline image.
    ``app_name`` is the driver's own report at capture time, which is what
    makes the D19 window-identity check possible: a window that now belongs to
    another app is not the window the person approved.
    """

    target: str
    app: str
    pid: int
    window_id: int
    #: The driver's report of which app owns this window right now. None means
    #: it could not say, which fails closed — see thumbnails.decide_capture.
    app_name: str | None = None
    #: Optional window title at capture time (used only for the local vault /
    #: private-site privacy floor, never sent on the wire).
    window_title: str = ""
    #: Every node the walk returned, INCLUDING tokenless ones. The password
    #: check reads the whole walk: a password field is exactly the kind of node
    #: a filter drops from the clickable set.
    roles: tuple[str, ...] = ()
    #: Text fields in the walk that carry no name. GTK4 reports a password
    #: entry as an unnamed "text box", exactly like an empty entry, so one of
    #: these may be a password field the roles cannot show (computer-use rig,
    #: 2026-10-23): the picture is skipped.
    unnamed_text_fields: int = 0
    degraded: bool = False
    truncated: bool = False
    #: The driver's own verdict on whether the frame is trustworthy. None
    #: means it did not report either way (which is not a refusal); only an
    #: explicit False skips.
    frame_valid: bool | None = None
    image_mime: str | None = None
    image_base64: str | None = None
    image_width: int | None = None
    image_height: int | None = None


@dataclass(frozen=True)
class Candidate:
    """One complete, bounded action the client is willing to execute.

    ``arguments`` is the WHOLE call. Nothing is filled in later, and nothing
    the chooser returns is merged into it — the chooser returns an ID and the
    ID selects this object unchanged. That is the boundary the whole design
    rests on, and it is why ``validate_choice`` can be three lines of
    comparison rather than a sanitiser.
    """

    candidate_id: str
    tool_name: str
    arguments: dict[str, Any]
    description: str
    snapshot_id: str
    #: Kept for the audit trail and the prompt — which element this targets,
    #: in human terms, since the token itself is unreadable.
    target_description: str = ""

    def chooser_view(self) -> dict[str, str]:
        """What the decision model is allowed to see.

        ⚠ ID AND DESCRIPTION ONLY. Not the tool name, not the arguments, not
        the element token, not the app. Cua's guide states the same boundary
        for jev-use — the request *"cannot contain Driver tool names or
        arguments, screenshot bytes, or environment data"* — and it is worth
        keeping even against a local chooser: the decision layer stays LESS
        privileged than the gate, which is the right way round and the
        opposite of a model driving raw tools.
        """
        return {"id": self.candidate_id, "description": self.description}


@dataclass
class ChoiceRequest:
    """What is sent to a chooser. Constructed from candidates, never raw."""

    goal: str
    snapshot_id: str
    candidates: list[dict[str, str]] = field(default_factory=list)
    history: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Choice:
    """What a chooser returns: an ID and nothing that could become an action."""

    candidate_id: str
    confidence: float | None = None
    #: Which chooser produced this, for telemetry and for the audit row.
    source: str = "unknown"
