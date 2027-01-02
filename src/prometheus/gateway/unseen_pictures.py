"""A picture the model did not see: what the model is told, and what the person is told.

Every way a picture can arrive (the apps' ``chat_upload``, ``POST /api/chat``, Telegram, Discord, Slack) says it
through here, so none of them can fall back to a bare file name. A model handed only
``[The user sent an image: photo.png]`` described a picture it never saw, and nobody was told.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from prometheus.utils.file_extract import attachment_note


@dataclass(frozen=True)
class Unseen:
    """Why a picture was not seen, worded for the model and for the person."""

    to_model: str
    to_person: str


#: The model takes no pictures: known before asking, or its server said so.
CANNOT_SEE = Unseen("the model here cannot read pictures", "the model here can't read pictures.")
#: Asked, and no description came back. Nobody has said whether this model takes pictures.
NOT_READ = Unseen("it could not be read", "the model here didn't read it, and may not be able to read pictures.")
#: The same from a model that does take pictures.
FAILED = Unseen("it could not be read", "reading it failed.")
NOT_STORED = Unseen(
    "it could not be stored for analysis", "it couldn't be saved on the computer Prometheus runs on.")
NOT_RECEIVED = Unseen("it was not received", "it wasn't received.")
#: These two bring in text only, whatever the model.
SLACK = Unseen("pictures sent in Slack are not read", "Prometheus doesn't read pictures sent in Slack.")
API_CHAT = Unseen("pictures sent this way are not read", "POST /api/chat takes text only.")


def unseen_note(why: Unseen, *, names: Sequence[str] = (), count: int = 1) -> str:
    """The bracketed note that stands in for *count* pictures in the message the model reads.

    The apps show that message to the person as well, in their own bubble, so it is worded to be read by both. The
    file names come before the instruction: they are the sender's words, and the last ones are ours.
    """
    count = max(count, len(names))
    if count > 1:
        return attachment_note(
            f"The user sent {count} pictures{_listed(names)}. They were not seen: {why.to_model}. "
            "Do not guess what they show, from a file name or anything else. Say you could not see them.")
    return attachment_note(
        f"The user sent a picture{_listed(names)}. It was not seen: {why.to_model}. "
        "Do not guess what it shows, from a file name or anything else. Say you could not see it.")


def unseen_in_chat(why: Unseen, *, names: Sequence[str] = (), count: int = 1) -> str:
    """The note that stands in for *count* pictures a chat holds, in a request to a model that can't see them
    (``engine/pictures.py``). The chat may already say what they show: a model that saw them can have answered."""
    count = max(count, len(names))
    what, it, they = (f"{count} pictures", "them", "they show") if count > 1 else ("a picture", "it", "it shows")
    return attachment_note(
        f"The user sent {what}{_listed(names)}. You have not seen {it}: {why.to_model}. "
        f"Do not guess what {they}, from a file name or anything else. What this chat already says about {it} still "
        f"stands. When it matters, say you could not see {it}.")


def unseen_notice(why: Unseen, *, names: Sequence[str] = (), count: int | None = 1) -> str:
    """The sentence for the person who sent *count* pictures. ``None``: an album, whose size is not known."""
    if count is None:
        what = "the pictures" if why is CANNOT_SEE else "one or more of the pictures"
    else:
        count = max(count, len(names))
        what = f"the {count} pictures" if count > 1 else "the picture"
    return f"I couldn't see {what} you sent{_listed(names)}: {why.to_person}"


def _listed(names: Sequence[str]) -> str:
    """`` (a.png, b.png)``, each on one line and no longer than a file name needs to be recognised."""
    short = [n if len(n) <= 60 else f"{n[:40]}…{n[-16:]}" for n in (" ".join(n.split()) for n in names)]
    return f" ({', '.join(short)})" if short else ""


#: How the picture parts of a chat message are spelled (OpenAI's two forms, Anthropic's).
_PICTURE_PARTS = frozenset({"image_url", "input_image", "image"})


def text_and_pictures(content: Any) -> tuple[str, int] | None:
    """The text of a message's *content* and how many pictures it carries: a string, or a list of text and picture
    parts. None when it is neither."""
    if isinstance(content, str):
        return content, 0
    if not isinstance(content, list):
        return None
    texts: list[str] = []
    pictures = 0
    for part in content:
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("text", "input_text") and isinstance(part.get("text"), str):
            texts.append(part["text"])
        elif kind in _PICTURE_PARTS:
            pictures += 1
        else:
            return None
    return "\n".join(t for t in texts if t), pictures
