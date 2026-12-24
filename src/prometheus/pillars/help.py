"""Help mode: show a confident skill pick to the model as a suggestion.

Help mode is ``pillars.shadow.apply: [skill_surface]`` (the settings page's
"help"). It covers skills only: ``tool_surface`` and ``pre_tool_guard`` stay
record-only (``shadow._validate_apply`` refuses them).

How a turn uses it (``engine/agent_loop.py``, at turn start):

1. The skill_surface consult, and the tool_surface consult when the seam
   observes it, are enqueued with futures the seam's worker completes with the
   recorded ``shadow.Pick``.
2. The turn waits at most ``HELP_WAIT_S`` for them. Late, abstaining, failed,
   made without the message, or below ``pillars.shadow.skill_min_confidence``
   (default 0.40) means no suggestion: the turn carries on as in watch mode.
3. **A tool that already fits wins.** When the tool pick confidently names a
   tool this run already has, and is at least as sure as the skill pick, no
   skill is suggested: on the 9B a skill hint next to a fitting tool made it
   wander ("Send 'running late' to my Slack" loaded the slack skill and never
   sent). A surer skill pick is still shown (an Excalidraw diagram: the skill
   at 0.96, image_generate at 0.94). The tool pick is never shown; it can only
   hold a skill suggestion back. tool_surface stays record-only.
4. A pick is shown only if the run already allows it (:func:`allowed_skill`):
   the run advertises the ``skill`` tool (its profile and session allow it),
   the skill exists, and in a bot run it is one of the bot's skills.
5. The suggestion is text the daemon writes itself, never the pillar's: the
   skill's name and description from the skill registry, and that a tool which
   does the job directly comes first. It is added to the turn's own message in
   the request copy only (never to history, the session or the advertised tool
   list, so the prompt cache keeps the system prompt and tools), every round
   of that turn, and the row is marked ``applied = 1`` when a request first
   carries it. Every call the model then makes goes through the gate and
   approvals as before.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from prometheus.pillars.shadow import DEFAULT_SKILL_MIN_CONFIDENCE, POINT_SKILL_SURFACE, POINT_TOOL_SURFACE, Pick

log = logging.getLogger(__name__)

#: Seconds a turn waits at most, at its start, for the picks. Measured on the mini with Instinct 0.2.1
#: (local 1.7B, 116 skills): a warm consult 15-18 ms, the first after a spawn ~0.4 s, a cold start
#: ~6 s (that turn gets no suggestion). A pick that is in sooner ends the wait sooner.
HELP_WAIT_S = 0.5
#: The tool pick's confidence at or above which a fitting tool holds a skill suggestion back.
TOOL_FITS_MIN_CONFIDENCE = 0.40
#: The default floor (``pillars.shadow.skill_min_confidence``). In Review #2's run the one
#: false skill pick on a plain question scored 0.27; the lowest right skill pick 0.43.
MIN_CONFIDENCE = DEFAULT_SKILL_MIN_CONFIDENCE
#: Bound on the description a suggestion carries.
_MAX_SKILL_DESC_CHARS = 300

HEADER = "[Suggestion from Prometheus, not from the user. Use it if it fits, ignore it if not.]"


@dataclass(frozen=True, slots=True)
class Suggestion:
    """One pick that will be shown: which point, what, the text, and its ``hook_calls`` row."""

    point: str
    name: str
    text: str
    row_id: int | None


async def wait_for_picks(
    pending: Mapping[str, concurrent.futures.Future[Pick | None]],
    wait_s: float = HELP_WAIT_S,
) -> dict[str, Pick]:
    """Wait at most *wait_s* for the picks; the ones that came, by point.

    A pick still out when the time is up is cancelled: the worker records its row
    as usual and nobody reads the answer.
    """
    if not pending:
        return {}
    by_future = {asyncio.wrap_future(fut): point for point, fut in pending.items()}
    try:
        done, _ = await asyncio.wait(by_future, timeout=max(0.0, wait_s))
    finally:
        for fut in pending.values():
            if not fut.done():
                fut.cancel()
        for afut in by_future:
            if not afut.done():
                afut.cancel()
    out: dict[str, Pick] = {}
    for afut in done:
        if afut.cancelled():
            continue
        pick = afut.result() if afut.exception() is None else None
        if isinstance(pick, Pick):
            out[by_future[afut]] = pick
    return out


def min_confidence_of(seam: Any) -> float:
    """The seam's ``skill_min_confidence``, or the default for a seam without a config."""
    value = getattr(getattr(seam, "config", None), "skill_min_confidence", None)
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return MIN_CONFIDENCE


def picked_name(pick: Pick | None, point: str, *, min_confidence: float = MIN_CONFIDENCE) -> str | None:
    """The skill (or, for the tool-fits check, tool) name a pick names, when it counts at all; else None.

    Shown only when the pillar answered (not abstained, not failed) having seen the
    message (``Pick.goal_sent``), the choice is one of the offered ids (``shadow._row`` already dropped anything else), and the
    confidence is a finite number at or above *min_confidence*.
    """
    if pick is None or pick.outcome != "ok" or not pick.goal_sent:
        return None
    prefix = "skill:" if point == POINT_SKILL_SURFACE else "tool:" if point == POINT_TOOL_SURFACE else None
    choice = pick.choice
    if prefix is None or not isinstance(choice, str) or not choice.startswith(prefix):
        return None
    name = choice[len(prefix):]
    conf = pick.confidence
    if not name or conf is None or not math.isfinite(conf) or conf < min_confidence:
        return None
    return name


def allowed_skill(name: str, *, advertised: Iterable[str], registry: Any) -> Any | None:
    """The skill to suggest, or None when this run may not use it.

    The run must advertise the ``skill`` tool (its profile and session allow it),
    the skill must exist, and in a bot run it must be one of the bot's skills.
    """
    if "skill" not in set(advertised):
        return None
    try:
        skill = registry.get(name)
    except Exception:  # noqa: BLE001 - a registry problem means no suggestion
        return None
    if skill is None:
        return None
    from pathlib import Path

    from prometheus.engine.tool_context import bot_skill_permitted

    stem = Path(skill.path).stem if getattr(skill, "path", None) else None
    if not bot_skill_permitted(getattr(skill, "name", name), file_stem=stem):
        return None
    return skill


def skill_hint(name: str, description: str) -> str:
    """A skill suggestion: its name and description, that a fitting tool comes first, and how to load it.

    The tool-first sentence measured better on the 9B than the bare "load it first" (finished results in
    the skill's format 12/12 against 10/12 on six made-up skill tasks).
    """
    desc = " ".join(str(description or "").split())[:_MAX_SKILL_DESC_CHARS]
    about = f" ({desc})" if desc else ""
    return (f"The skill `{name}` may help with this message{about}. If one of your tools does what the message "
            f'asks directly, use that tool. Otherwise load the skill first with the skill tool: name="{name}", '
            f"and follow it.")


def suggestions(
    picks: Mapping[str, Pick],
    *,
    advertised: Iterable[str],
    skill_registry: Any,
    min_confidence: float = MIN_CONFIDENCE,
    tool_pick_expected: bool = False,
) -> list[Suggestion]:
    """The skill pick that will be shown, if any: confident, a skill this run may use, and no fitting tool.

    *picks* holds what came in time. When the turn also asked for the tool pick
    (*tool_pick_expected*) and it did not come, nothing is shown: a late answer is
    no answer, and the check it would have made is not skipped.
    """
    out: list[Suggestion] = []
    names = tuple(advertised)
    if tool_pick_expected and POINT_TOOL_SURFACE not in picks:
        return out
    skill_pick = picks.get(POINT_SKILL_SURFACE)
    name = picked_name(skill_pick, POINT_SKILL_SURFACE, min_confidence=min_confidence)
    tool_pick = picks.get(POINT_TOOL_SURFACE)
    tool = picked_name(tool_pick, POINT_TOOL_SURFACE, min_confidence=TOOL_FITS_MIN_CONFIDENCE)
    if (tool and tool in names and tool_pick is not None and skill_pick is not None
            and (tool_pick.confidence or 0.0) >= (skill_pick.confidence or 0.0)):
        return out  # the tool fits at least as well; a surer skill pick is still shown
    if name and skill_registry is not None and skill_pick is not None:
        skill = allowed_skill(name, advertised=names, registry=skill_registry)
        if skill is not None:
            out.append(Suggestion(
                point=POINT_SKILL_SURFACE,
                name=str(skill.name),
                text=skill_hint(str(skill.name), str(getattr(skill, "description", "") or "")),
                row_id=skill_pick.row_id,
            ))
    return out


def turn_anchor(messages: list[Any]) -> Any | None:
    """The message a person sent to start this turn, or None (help mode then does nothing).

    It must be the last message when the turn starts: the owner's own words (provenance
    ``user``), with text, and no tool results in it. A turn started by a task, a cron job
    or a group member gets no suggestion; nor does a caller that is not the owner though
    its message is stored as ``user`` (``engine.messages.NOT_THE_OWNER``: a scoped device,
    the Paperclip gateway, whose prompt carries an outside tracker's text), nor a bot's
    unattended run (the loop checks that, since a routine's prompt carries provenance ``user``).
    """
    from prometheus.engine.messages import NOT_THE_OWNER, ImageBlock, TextBlock

    if not messages:
        return None
    last = messages[-1]
    if getattr(last, "role", None) != "user" or getattr(last, "provenance", "user") != "user":
        return None
    if getattr(last, "author", None) in NOT_THE_OWNER:
        return None
    content = list(getattr(last, "content", None) or [])
    if not content or any(not isinstance(b, (TextBlock, ImageBlock)) for b in content):
        return None
    if not any(isinstance(b, TextBlock) and b.text.strip() for b in content):
        return None
    return last


def with_tail(messages: list[Any], anchor: Any, text: str) -> tuple[list[Any], bool]:
    """*messages* with *text* added to a copy of *anchor*; and whether it was there to add to.

    The anchor is found by identity (``render_messages_for_model`` passes a trusted
    message through as itself); the list and the stored message are never changed.
    """
    if not text or anchor is None:
        return messages, False
    from prometheus.engine.messages import TextBlock

    for i in range(len(messages) - 1, -1, -1):
        if messages[i] is anchor:
            out = list(messages)
            out[i] = anchor.model_copy(update={"content": [*anchor.content, TextBlock(text=text)]})
            return out, True
    return messages, False


def render(suggestions: Iterable[Suggestion]) -> str:
    """The text added at the tail of the turn's message: empty when there is nothing to show."""
    lines = [s.text for s in suggestions if s.text]
    if not lines:
        return ""
    return "\n\n" + HEADER + "\n" + "\n".join(lines)
