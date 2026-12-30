"""The tool calls the output limit cut in one turn, and what the person is told.

A cut call never runs. The model is told to send it in smaller pieces, and may
still say it is done, so the turn keeps the calls that were cut until something
makes them good. What is left when the turn ends goes into its last message.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

_TARGET_KEYS = ("path", "file_path", "filename")
_JSON_TARGET_RE = re.compile(r'"(?:path|file_path|filename)"\s*:\s*("(?:[^"\\\n]|\\.){1,300}")')
_XML_TARGET_RE = re.compile(r"<parameter=(?:path|file_path|filename)>\s*([^\s<][^\n<]{0,299}?)\s*</parameter>")


def call_target(arguments: object) -> str | None:
    """The file a call is about: from its arguments, or from the text of a cut call
    when the path was complete. None when the call names no file."""
    if isinstance(arguments, dict):
        for key in _TARGET_KEYS:
            value = arguments.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None
    if not isinstance(arguments, str):
        return None
    # The call's own style only: a page of JSON in an XML call has keys of its own.
    xml, brace = arguments.find("<function="), arguments.find("{")
    if xml != -1 and (brace == -1 or xml < brace):
        match = _XML_TARGET_RE.search(arguments)
        return match.group(1) if match else None
    match = _JSON_TARGET_RE.search(arguments)
    if match is None:
        return None
    try:
        return str(json.loads(match.group(1))).strip() or None
    except json.JSONDecodeError:
        return None


def _same_file(one: str, other: str) -> bool:
    """``a.html`` and ``/work/a.html`` are taken for the same file, one of them sent
    relative; ``a.html`` and ``docs/a.html`` are two files."""
    one, other = one.removeprefix("./"), other.removeprefix("./")
    if one.startswith(("/", "~")) == other.startswith(("/", "~")):
        return one == other
    return one.endswith("/" + other) or other.endswith("/" + one)


@dataclass
class _Cut:
    name: str
    target: str | None
    limit: int
    worked_around: bool = False  # something since may have done its work

    def __str__(self) -> str:
        about = f" for {self.target}" if self.target and self.target.isprintable() else ""
        return f"A {self.name} call{about} was cut off at the output limit ({self.limit} tokens) and was not run."


class CutCalls:
    """The cut calls of one turn that nothing has made good yet."""

    def __init__(self) -> None:
        self._cuts: list[_Cut] = []
        self._empty_reply_limit: int | None = None

    def cut(self, name: str, target: str | None, limit: int) -> None:
        self._cuts = [c for c in self._cuts if (c.name, c.target) != (name, target)]
        self._cuts.append(_Cut(name, target, limit))

    def empty_reply(self, limit: int) -> None:
        """A whole reply's worth of tokens and nothing on the wire. The server may have kept
        a call back, or thinking it does not send used the reply: which one is unknown."""
        self._empty_reply_limit = limit

    def forget_empty_reply(self) -> None:
        self._empty_reply_limit = None

    def succeeded(self, name: str, arguments: object, *, read_only: bool) -> None:
        """A call that ran and worked: it can make a cut one good, or do its work another way."""
        self._empty_reply_limit = None
        target, left = call_target(arguments), []
        for cut in self._cuts:
            both_known = target is not None and cut.target is not None
            same_file = both_known and _same_file(str(target), str(cut.target))
            if name == cut.name and (same_file or read_only):
                continue  # the call itself, sent again
            if not read_only and (same_file or not both_known):
                cut.worked_around = True
            left.append(cut)
        self._cuts = left

    @property
    def unanswered(self) -> bool:
        """Is there a cut call that nothing since can have made up for?"""
        return any(not c.worked_around for c in self._cuts)

    def notice(self, *, reply_limit: int | None = None, tools_offered: bool = False) -> str:
        """What the person reads at the end of the turn; empty when there is nothing to tell.

        *reply_limit* is the limit that cut the last reply itself. That reply may
        have been writing a call its server kept back (nothing on the wire says
        so), so when tools were offered it says what did not happen.
        """
        parts = [str(c) for c in self._cuts]
        if any(c.worked_around for c in self._cuts):
            parts.append("Something else ran since that may have done it: check the result.")
        if self._empty_reply_limit is not None:
            parts.append(f"An earlier reply reached the output limit ({self._empty_reply_limit} tokens) "
                         f"before any of it arrived.")
        if reply_limit is not None:
            parts.append(f"This reply was cut off at the output limit ({reply_limit} tokens).")
            if tools_offered:
                parts.append("If it was about to write a file or use a tool, that did not happen.")
        if not parts:
            return ""
        return "\n\n⚠ " + " ".join(parts) + " Ask for it in smaller parts, or raise max_output_tokens for this model."
