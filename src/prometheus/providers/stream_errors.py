"""An error a server sends after it has answered 200: ``data: {"error": ...}`` inside the stream.

llama.cpp, vLLM, TensorFold and LM Studio all report trouble this way once a reply has begun, and TensorFold sends "this
chat is too long" so. Skipped, the reply just stopped, or looked empty, and nobody was told why. It is raised as the
same error the server would have given before the reply, so retrying, shortening the chat and the message to the user
all work as they do there.
"""

from __future__ import annotations

from typing import Any

import httpx


def raise_stream_error(chunk: Any, response: httpx.Response) -> None:
    """Raise ``httpx.HTTPStatusError`` when *chunk*, one event of *response*'s stream, is an error."""
    if not isinstance(chunk, dict) or not chunk.get("error"):
        return
    error = chunk["error"]
    failed = httpx.Response(_status(error), json={"error": error}, request=response.request)
    text = error.get("message") if isinstance(error, dict) else error
    raise httpx.HTTPStatusError(
        f"the server reported an error during its reply: {str(text or error)[:500]}",
        request=response.request, response=failed,
    )


def _status(error: Any) -> int:
    """The HTTP status this error stands for: the one it names, else the one its kind is usually sent with."""
    from prometheus.api.turn_errors import is_context_overflow

    if is_context_overflow(error):
        return 400
    if not isinstance(error, dict):
        return 500
    for key in ("code", "status"):
        try:
            code = int(error.get(key) or 0)
        except (TypeError, ValueError):
            continue
        if 400 <= code <= 599:
            return code
    kind = f"{error.get('type')} {error.get('code')}".lower()
    if "rate_limit" in kind or "quota" in kind:
        return 429
    return 400 if "invalid_request" in kind else 500
