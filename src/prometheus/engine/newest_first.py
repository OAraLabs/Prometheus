"""The newest message comes first: what a turn on a LOCAL model is shown about the order of the chat.

WHY THIS EXISTS
---------------
Seen on a 0.10.11 install with a local 9B model (reproduced with stand-ins before any change, see the PR): a chat
held an old task that had not finished, and "what model is this?" was answered by resuming that task for 8
minutes and 41 tool calls. A second message sent meanwhile fared worse. The web bridge adds a message the moment
it arrives, so it lands in the RUNNING turn's list, between that turn's rounds, directly before a tool call the
model made without having seen it. The turn that later answers it is then sent a conversation whose last row is
the running turn's final reply, with the question buried above it; measured on main with a real local 9B, that
turn went back to the old task instead of answering.

WHAT IT DOES, LOCAL ROUTES ONLY
-------------------------------
Nothing here changes what is stored: the session list, the LCM rows and their ordinals are untouched. It changes
only the copy of the messages one request carries (the same per-call channel ``render_messages_for_model``
and the help tail use), and only when the round goes to a local model. A cloud route is sent exactly what it was
sent before.

* A message sent for a LATER turn (waiting behind the running one, or held after Stop) is left out of the
  running turn's requests. It waits for its own turn; half-seeing it between two of another turn's rounds is
  what made the running turn's history read as if it had answered the question with a tool call.
* A turn that answers a message which arrived mid-turn is shown that message after the rows that landed below it
  (a *placement*), so the conversation the model reads ends on the question it is answering. The web bridge
  computes the placement when the turn starts and keeps it for the session, so later turns read the same order.
* After a turn the person STOPPED, the request says so in one short line (:data:`STOP_MARK`), right after the last
  row that turn left: the first line of the person's next message, in the request's copy only (never stored).
  Without it the model reads a task cut off mid-work, and on a real local 9B it went back to the stopped task
  after a send-on in 3 runs of 7. It goes inside the person's message rather than in a message of its own so the
  roles still alternate: some local chat templates (Gemma's) refuse two user turns in a row.
* Nothing else is added. A note on the newest message ("reply to what it asks; earlier turns are
  background") was tried and measured on a real local 9B (2027-01-01): it did not help a question answered after
  Stop or after a running turn, and with it a short question after unfinished work went back to the old task in
  3 runs of 11, against none of 6 without it. The order alone is the change.

Source: novel code for Prometheus, 2026-12-31.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

@dataclass
class TurnView:
    """What one turn is answering, and what it must not see yet.

    ``own`` are the person's messages this turn answers, oldest first (one for an ordinary send; every held
    message for a send-on). ``hidden`` returns the messages sent for a later turn (waiting, or held after Stop),
    read live on every request because one can arrive mid-turn. ``placements`` are ``(message, anchor)`` pairs,
    in order: show *message* directly after *anchor*. They belong to the session (the web bridge keeps them), so
    a later turn reads an earlier answer where that answer was read.
    """

    own: tuple[Any, ...] = ()
    hidden: Callable[[], Iterable[Any]] = field(default=lambda: ())
    placements: Sequence[tuple[Any, Any]] = ()
    #: The last row each turn the person stopped left in the chat, oldest first (kept by the web bridge).
    stops: Sequence[Any] = ()


#: What a local model reads right after the rows of a turn the person stopped.
STOP_MARK = "[The person stopped this task here.]"


#: Set by the web bridge around ``run_loop`` for the turn it runs. None elsewhere (Telegram, the CLI, cron): those
#: add a message inside the turn lock, so the turn's own message is always the last one and nothing is hidden.
TURN_VIEW: ContextVar[TurnView | None] = ContextVar("prometheus_newest_first_turn_view", default=None)


def is_person_message(message: Any) -> bool:
    """A message a person typed: user role, the owner's or a member's, with text, and no tool results in it."""
    from prometheus.engine.messages import TextBlock, ToolResultBlock

    if getattr(message, "role", None) != "user":
        return False
    if getattr(message, "provenance", "user") not in ("user", "member"):
        return False
    content = list(getattr(message, "content", None) or [])
    if any(isinstance(b, ToolResultBlock) for b in content):
        return False
    return any(isinstance(b, TextBlock) and b.text.strip() for b in content)


def turn_for_run(messages: Sequence[Any]) -> TurnView:
    """The view this run uses: the bridge's when it set one, else the person's message that ends the list."""
    view = TURN_VIEW.get()
    if view is not None:
        return view
    if messages and is_person_message(messages[-1]):
        return TurnView(own=(messages[-1],))
    return TurnView()


def request_view(messages: list[Any], view: TurnView) -> list[Any]:
    """The order one request shows: *messages* without what waits for a later turn, placements applied.

    Returns *messages* itself when nothing moves, so a turn with no waiting message and no placement sends the
    list it always sent. Identity throughout: a message is found as itself, never by its text.
    """
    own_ids = {id(m) for m in view.own}
    try:
        hidden_ids = {id(m) for m in view.hidden()} - own_ids
    except Exception:  # noqa: BLE001 - a broken registry must never cost the turn
        hidden_ids = set()
    out = [m for m in messages if id(m) not in hidden_ids] if hidden_ids else list(messages)
    for message, anchor in view.placements:
        if id(message) in hidden_ids:
            continue
        i = _index_of(out, message)
        if i is None:
            continue
        moved = out.pop(i)
        j = _index_of(out, anchor)
        if j is None:
            out.insert(i, moved)  # its anchor is gone (compacted away): leave it where it was
            continue
        out.insert(j + 1, moved)
    if len(out) == len(messages) and all(a is b for a, b in zip(out, messages)):
        return messages
    return out


def with_stop_marks(messages: list[Any], stops: Sequence[Any]) -> list[Any]:
    """*messages* with :data:`STOP_MARK` as the first line of the owner's message after each row in *stops*.

    Rows are found by identity. The message that carries the line is a copy; the stored one is never changed.
    When what follows a stop row is not the owner's own message (a member's, a scheduled prompt, a tool result, or
    nothing yet), nothing is added there: a message of its own would put two user turns in a row, and a member's
    message would seem to say it. Returns *messages* itself when nothing is added.
    """
    if not stops:
        return messages
    stop_ids = {id(m) for m in stops}
    marks = [i + 1 for i, m in enumerate(messages[:-1])
             if id(m) in stop_ids and _is_owner_message(messages[i + 1])]
    if not marks:
        return messages
    from prometheus.engine.messages import TextBlock

    out = list(messages)
    for i in marks:
        m = out[i]
        content = list(m.content)
        # Its first text block gets the line and a blank line on top (the wire joins a message's text blocks with
        # a space, so a block of its own would run the line into the person's words).
        at = next(j for j, b in enumerate(content) if isinstance(b, TextBlock))
        content[at] = content[at].model_copy(update={"text": f"{STOP_MARK}\n\n{content[at].text}"})
        out[i] = m.model_copy(update={"content": content})
    return out


def _is_owner_message(message: Any) -> bool:
    return is_person_message(message) and getattr(message, "provenance", "user") == "user"


def stop_row(messages: Sequence[Any], hidden: Iterable[Any]) -> Any:
    """The last row a stopped turn left: the last message that is not one waiting for a later turn, or None."""
    hidden_ids = {id(m) for m in hidden}
    return next((m for m in reversed(messages) if id(m) not in hidden_ids), None)


def placement_for(messages: Sequence[Any], own: Sequence[Any], hidden: Iterable[Any]) -> list[tuple[Any, Any]]:
    """Where a starting turn's own messages must be read: after the last row that is neither its own nor hidden.

    Empty when they are already the last rows the model would see (the ordinary case). Called by the web bridge
    once, when the turn takes the session; the placements it returns are kept for the session.
    """
    if not own:
        return []
    own_ids = {id(m) for m in own}
    hidden_ids = {id(m) for m in hidden} - own_ids
    skip = own_ids | hidden_ids
    visible = [m for m in messages if id(m) not in hidden_ids]
    tail = visible[-len(own):]
    if len(tail) == len(own) and all(a is b for a, b in zip(tail, own)):
        return []
    anchor = next((m for m in reversed(messages) if id(m) not in skip), None)
    if anchor is None:
        return []
    pairs: list[tuple[Any, Any]] = []
    for message in own:
        pairs.append((message, anchor))
        anchor = message
    return pairs


def _index_of(messages: Sequence[Any], target: Any) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        if messages[i] is target:
            return i
    return None
