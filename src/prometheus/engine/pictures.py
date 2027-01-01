"""Pictures a conversation holds, and a model that can't see them.

A picture stays in its chat as an ``ImageBlock``, and the chat can outlive the model that saw it: it is moved to a
text-only model, its server is restarted without vision, or ``vision: true`` was wrong. Sent as it is, the picture
then fails that message and every later one. So the loop puts it in words first, for the one request: the stored
message keeps the picture, and a model that sees gets it again.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from prometheus.engine.messages import ContentBlock, ConversationMessage, ImageBlock, TextBlock
from prometheus.utils.file_extract import take_image_names

if TYPE_CHECKING:
    from prometheus.gateway.unseen_pictures import Unseen

log = logging.getLogger(__name__)


class Pictures:
    """The pictures of one run of the loop, and the providers that refused them."""

    def __init__(self) -> None:
        self._refused: list[Any] = []
        self._told: set[int] = set()
        self._why: Unseen | None = None  # the last request's pictures went in words, and why
        self._new: list[tuple[int, str]] = []  # those nobody had answered yet: the block's id, its file name
        self._sent = False  # it carried a picture
        self._held_back = False  # the fallback answers for a model that was not sent them

    def for_model(self, messages: list[ConversationMessage], provider: Any) -> list[ConversationMessage]:
        """*messages* as *provider* can take them: the same ones, or with each picture in words."""
        self._why, self._new, self._sent = None, [], False
        # A message can also be a dict already in a server's own form. That is handed over as it is.
        held = [i for i, m in enumerate(messages) if getattr(m, "role", None) == "user" and _pictures(m)]
        if not held:
            return messages
        refused = any(p is provider for p in self._refused)
        cannot = refused or getattr(provider, "can_see", None) is False
        if not cannot and not self._held_back and getattr(provider, "supports_vision", False):
            self._sent = True
            return messages
        from prometheus.gateway.unseen_pictures import CANNOT_SEE, NOT_READ

        self._why = CANNOT_SEE if cannot else NOT_READ
        answered = max((i for i, m in enumerate(messages) if getattr(m, "role", None) == "assistant"), default=-1)
        out = list(messages)
        for i in held:
            out[i], unseen = _in_words(messages[i], self._why)
            if i > answered:
                self._new += [(id(block), name) for block, name in unseen]
        return out

    async def sees_again(self, provider: Any) -> bool:
        """Does *provider*'s server take pictures again? Asked when the last request put them in words only because
        that server had refused one in an earlier run: it may have been restarted with vision since."""
        if (
            self._why is None or self._held_back or not getattr(provider, "supports_vision", False)
            or any(p is provider for p in self._refused)
        ):
            return False
        if await provider.can_see_now() is False:
            self._refused.append(provider)  # once a run is enough
            return False
        return True

    def refused(self, provider: Any, exc: BaseException) -> bool:
        """Did *provider* fail the last request because of its pictures? It gets them in words from here on."""
        from prometheus.tools.builtin.vision import _refused_the_picture

        if not self._sent or not _refused_the_picture(exc):
            return False
        log.warning("the model's server refused the chat's pictures; asking again with words in their place")
        self._refused.append(provider)
        provider.picture_refused()
        return True

    def fell_back(self) -> None:
        """Another model answers from here on. It is sent the pictures only where the model it stands in for was: that one
        not seeing them is no reason to show them to another."""
        self._held_back = self._why is not None
        self._why, self._new = None, []

    def notice(self) -> str | None:
        """What to tell the person about the request just answered: the new pictures that went in words, once each.
        None when there is none. A picture the chat already had an answer after is the model's business only."""
        new = [(block, name) for block, name in self._new if block not in self._told]
        if self._why is None or not new:
            return None
        from prometheus.gateway.unseen_pictures import unseen_notice

        self._told.update(block for block, _name in new)
        return unseen_notice(self._why, names=[name for _block, name in new if name], count=len(new))


def _pictures(message: ConversationMessage) -> list[ImageBlock]:
    return [b for b in message.content if isinstance(b, ImageBlock)]


def _in_words(message: ConversationMessage, why: Unseen) -> tuple[ConversationMessage, list[tuple[ImageBlock, str]]]:
    """A copy of *message* with its pictures in words, and the unseen ones with their file names ("" for none).

    The words go where the apps put the file names (``[Image: photo.png]``, which reads as a description), else
    where the first picture was.
    """
    from prometheus.gateway.unseen_pictures import unseen_in_chat

    pictures = _pictures(message)
    place: ContentBlock = pictures[0]
    names: list[str] = []
    after = ""
    for block in message.content:
        if isinstance(block, TextBlock):
            names, rest = take_image_names(block.text, len(pictures))
            if names:
                place, after = block, rest
                break
    named = zip(pictures, names + [""] * len(pictures))
    unseen = [(b, name) for b, name in named if not b.description]
    words = [b.placeholder_text() for b in pictures if b.description]
    if unseen:
        words.append(unseen_in_chat(why, names=[name for _b, name in unseen if name], count=len(unseen)))
    if after:
        words.append(after)
    content = [
        TextBlock(text="\n".join(words)) if b is place else b
        for b in message.content if b is place or not isinstance(b, ImageBlock)
    ]
    return message.model_copy(update={"content": content}), unseen
