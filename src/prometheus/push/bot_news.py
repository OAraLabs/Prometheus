"""A quiet push when a bot's run that nobody is watching ends with something in its chat (Beacon iOS "Piece 25").

A routine, a trigger, a folder or a run started over REST can finish while Beacon is closed, and until now nothing
told the phone. This is the one push that says so. It is off for every bot until its owner sets ``notify: news``.

What goes through Apple, and all of it: the bot's id, the id of the chat it wrote in (``bot:<id>:routine-<id>``, so the
routine's, trigger's or folder's id too, or the word a REST call gave for it) and, when the run failed, that it failed.
Those ids are names the owner chose. Never the bot's name, a chat's title, or a word of what was asked or said: the
phone puts its own name for the bot on the notification, and a phone that does not know the bot shows "A bot has news".

Who decides what:

  * ``BotRunner.run_turn`` (bots/runner.py) says THAT a run ended with something to tell (``BotRunEnd``), and only for a
    bot whose switch is on: not an owner's chat turn or an attended run (a person is there), not work handed over by
    another bot (that one's run tells), not a run that was stopped, paused or never began;
  * this module says what the push holds (``bot_news_body``) and how often one is sent (``BotNewsLog``);
  * ``PushDispatcher.push_bot_news`` says to whom: owner devices with no open socket.

A run that asks its owner something waits for the answer, so while the question stands there is the approval push and no
other. Once it has expired, Prometheus takes that notification back and the bot goes on without the answer; the end of
the run is then news like any other, or nothing at all would be left on the phone.

It is a direct call, not a SignalBus signal: a signal goes to every connected client, and a chat-only phone may not
know which bots there are.

Source: novel code for Prometheus, 2027-01-01.
"""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

#: A bot tells one device at most once in this many seconds. A bot that runs every ten minutes must not show up every
#: ten minutes; a later run inside the window sends nothing, whether it went well or not.
BOT_NEWS_WINDOW_SECONDS = 30 * 60.0
#: How many (device, bot) pairs are remembered. Far more than there are.
REMEMBERED = 512

#: What follows ``bot:<id>:`` in a chat Prometheus files a run under: ``main``, ``routine-<id>``, ``trigger-<id>``,
#: ``folder-<id>``. ``POST /api/bots/{id}/run`` takes any word there, and a push takes only a plain one.
_PLAIN_SUFFIX = re.compile(r"[A-Za-z0-9_-]{1,100}")


@dataclass(frozen=True)
class BotRunEnd:
    """One bot run that ended with something to tell its owner."""

    bot_id: str
    session_id: str
    failed: bool = False


def bot_news_body(end: BotRunEnd) -> dict[str, Any] | None:
    """The push for *end* (without ``node_pub``, which the dispatcher adds), or None when its bot id is not one.

    The chat's id is left out when it is not a plain one of that bot's: the phone opens it on a tap, and it passes
    through Apple. The push then says only which bot has news.
    """
    from prometheus.memory.session_kind import BOT_ID_PATTERN, BOT_SESSION_PREFIX

    bot_id, session_id = end.bot_id, end.session_id
    if not isinstance(bot_id, str) or not BOT_ID_PATTERN.fullmatch(bot_id):
        return None
    thread = f"{BOT_SESSION_PREFIX}{bot_id}"
    suffix = session_id.removeprefix(f"{thread}:") if isinstance(session_id, str) else ""
    plain = suffix != session_id and _PLAIN_SUFFIX.fullmatch(suffix) is not None
    return {
        "aps": {
            "alert": {"title": "Prometheus", "body": "A bot has news"},
            "category": "BOT_NEWS",
            "thread-id": thread,
            # Quiet, on purpose: no sound, and it lights no screen.
            "interruption-level": "passive",
            "mutable-content": 1,
        },
        "bot_id": bot_id,
        **({"session_id": session_id} if plain else {}),
        # Only ever ``true``: a run that went well says nothing about it.
        **({"failed": True} if end.failed is True else {}),
    }


class BotNewsLog:
    """Which device was told of which bot's news, and when.

    Memory only and bounded. A restart forgets, which costs at most one more push per bot and device.
    """

    def __init__(self) -> None:
        # (device id, bot id) -> when that device was last told of that bot's news.
        self._told_at: OrderedDict[tuple[str, str], float] = OrderedDict()

    def take_turn(self, device_id: str, bot_id: str, now: float) -> bool:
        """True when *device_id* may be told of *bot_id*'s news now, and counts it as told. Counted at the attempt, so
        sends that fail cannot become a run of retries."""
        key = (device_id, bot_id)
        last = self._told_at.get(key)
        if last is not None and 0 <= now - last < BOT_NEWS_WINDOW_SECONDS:
            return False
        self._told_at[key] = now
        self._told_at.move_to_end(key)
        while len(self._told_at) > REMEMBERED:
            self._told_at.popitem(last=False)
        return True
