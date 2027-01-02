"""Shared media services — vision, STT, and document budget helpers.

SPRINT G2: mechanical extraction of TelegramAdapter._describe_image /
_transcribe_audio / _truncate_for_context so the Discord adapter routes
attachments through the SAME services Telegram uses (images → vision
analysis, audio → Whisper STT, documents → context-budgeted extraction)
instead of duplicating them. Telegram delegates here; behaviour is pinned
byte-identical in tests/test_gateway_media_pins.py (written and run green
against the pre-refactor tree).
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from prometheus.gateway.unseen_pictures import CANNOT_SEE, FAILED, NOT_READ, Unseen

logger = logging.getLogger(__name__)


async def describe_image(
    image_path: str, *, provider: Any = None, model: str = "", unseen: list[Unseen] | None = None,
) -> str | None:
    """Run an image through VisionTool for a text description.

    *model* is the model *provider* serves the chat with. Ollama has no default
    and refuses a request that names none.

    Returns None on any failure (missing multimodal model, tool error), and
    appends why to *unseen*. Callers then say so, to the model and to the person
    (``gateway/unseen_pictures.py``), never only that a picture was sent.

    A model KNOWN to take no pictures is not asked (``provider_cannot_see``). One
    nobody has said anything about is, and a refusal is None like any failure.

    ⚠ THE TRY IS DELIBERATELY NARROW (#78's broad-except shape, and the
    reason #230 shipped). Setup — the imports, ``VisionTool()``, the
    input and the context — is OUR code with no I/O in it. If any of that
    raises it is a programming error, not "vision unavailable", and it
    MUST propagate: the beacon copy of this function died on an
    ``AttributeError`` in exactly that setup region and the broad
    ``except`` downgraded it to a log line and a ``None``, so every image
    upload silently produced no description and CI stayed green on two
    Python versions.

    Only ``tool.execute`` is guarded, because only it can fail for
    legitimate environmental reasons (no mmproj, model down, unreadable
    file). Even that is now loud: WARNING with the traceback plus a
    ``silent_failures`` telemetry row, so a chronically-broken vision path
    is countable instead of anecdotal.
    """
    from prometheus.gateway.media_cache import cached_image
    from prometheus.providers.registry import provider_cannot_see
    from prometheus.tools.base import ToolExecutionContext
    from prometheus.tools.builtin.vision import VisionInput, VisionTool

    why = unseen if unseen is not None else []
    # Only a picture a surface received and stored in the media cache (GHSA-v65x-3634-7pcm), never another path.
    resolved = cached_image(image_path)
    if resolved is None:
        logger.warning("Vision refused %s: it is not a stored upload in the media cache", image_path)
        why.append(NOT_READ)
        return None
    if await provider_cannot_see(provider):
        logger.info("Vision not tried for %s: the model takes no pictures", resolved.name)
        why.append(CANNOT_SEE)
        return None
    failed = FAILED if getattr(provider, "can_see", None) is True else NOT_READ
    tool = VisionTool()
    # The resolved path, the one just checked: not the name again, which a link swapped in could redirect.
    arguments = VisionInput(
        image_path=str(resolved), question="Describe this image in detail."
    )
    context = ToolExecutionContext(cwd=Path.cwd(), metadata={"provider": provider, "model": model})

    try:
        result = await tool.execute(arguments, context)
    except Exception as exc:
        logger.warning(
            "Vision analysis failed for %s: %s", image_path, exc, exc_info=True
        )
        _record_media_failure("describe_image", exc, {"image_path": image_path})
        why.append(failed)
        return None

    if not result.is_error and result.output:
        return result.output
    refused = (getattr(result, "metadata", None) or {}).get("takes_no_pictures") is True
    why.append(CANNOT_SEE if refused else failed)
    return None


def _record_media_failure(
    operation: str, exc: BaseException, ctx: dict[str, Any] | None = None
) -> None:
    """Best-effort ``silent_failures`` row for a swallowed media failure.

    Same shape as ``agent_loop``'s circuit-breaker reporting: never raises,
    so telemetry being unhappy can never turn a degraded image description
    into a crashed gateway.
    """
    try:
        from prometheus.telemetry.tracker import get_telemetry_handle

        tel = get_telemetry_handle()
        if tel is not None and hasattr(tel, "record_silent_failure"):
            tel.record_silent_failure(
                subsystem="media_services",
                operation=operation,
                exc=exc,
                context=ctx or {},
            )
    except Exception:  # pragma: no cover - telemetry must never mask the result
        logger.debug("media_services: record_silent_failure failed", exc_info=True)


async def transcribe_audio(
    audio_path: str, config: dict[str, Any] | None = None,
    notices: list[str] | None = None,
) -> str | None:
    """Run audio through WhisperSTT for transcription. Returns None on failure.

    *config* is the gateway's loaded prometheus.yaml (for ``stt.url``). A
    sentence for the person ("your speech-to-text server isn't answering",
    "... is answering again") is appended to *notices*, for the gateway to send
    to the chat.
    """
    try:
        from prometheus.tools.builtin.whisper_stt import WhisperSTTTool, WhisperSTTInput
        from prometheus.tools.base import ToolExecutionContext

        tool = WhisperSTTTool(config=config, notices=notices)
        result = await tool.execute(
            WhisperSTTInput(audio_path=audio_path),
            ToolExecutionContext(cwd=Path.cwd()),
        )
        if not result.is_error and result.output:
            return result.output
    except Exception as exc:
        logger.debug("Whisper STT unavailable: %s", exc)
    return None


def voice_input_available(config: dict[str, Any] | None = None) -> bool:
    """Whether :func:`transcribe_audio` can work on this computer: a client offers voice input only when it can.

    True when a remote speech-to-text server is set (``stt.url`` / ``whisper.url``, or a voice box the owner
    approved), or when a local Whisper engine and ffmpeg are both installed (an upload is rarely WAV, and the
    local engines are fed WAV). It says what is installed and configured, not that a remote server answers right
    now: one that is down is said in the chat when it is used, as it is on every other surface.
    """
    from prometheus.infra.voice_remote import remote_settings
    from prometheus.tools.builtin import whisper_stt

    try:
        if remote_settings("stt", config or {}) is not None:
            return True
    except (ValueError, TypeError):
        # A bad stt.timeout_seconds: transcription would fail the same way, so voice is not offered, and the
        # subscribe ack that asks this never fails because of it.
        return False
    return whisper_stt.whisper_engine_installed() and shutil.which("ffmpeg") is not None


def truncate_for_context(
    text: str,
    *,
    prometheus_config: dict[str, Any],
    system_prompt: str,
    tool_registry: Any,
    provider: Any = None,
) -> str:
    """Truncate extracted document text to fit the context window budget."""
    from prometheus.context.token_estimation import estimate_tokens

    doc_tokens = estimate_tokens(text)

    # Resolved through the same resolver every other context surface uses.
    # NOTE: this site was NOT producing a wrong value — the bare 24000 was a
    # dict-get default and the min() clamp below already held the result to
    # the server's real window. It is routed through the resolver for
    # consistency, and the clamp is KEPT so the output is unchanged: where
    # config is lower than the detected window, this path deliberately stays
    # conservative about how much document text it admits.
    from prometheus.context.budget import (
        LEGACY_FALLBACK_LIMIT,
        resolve_effective_limit,
    )
    from prometheus.providers.output_caps import reply_room

    server_ctx = getattr(provider, "server_context_size", None)
    _model = (prometheus_config.get("model") or {}).get("model") or None
    ctx_limit, _ctx_source = resolve_effective_limit(
        prometheus_config.get("context") or {},
        model=_model,
        # This provider IS the local one when it reports a window at all, so
        # model and local_model are the same name here.
        local_model=_model,
        detected_limit=server_ctx,
    )
    if ctx_limit is None:
        # Nothing detected and nothing configured. Truncation still has to
        # pick a length, so it falls back explicitly and stays conservative;
        # unlike a display surface, there is no "unknown" to render here.
        ctx_limit = server_ctx or LEGACY_FALLBACK_LIMIT
    elif server_ctx:
        ctx_limit = min(ctx_limit, server_ctx)

    # Calculate actual overhead from system prompt + tool schemas
    prompt_tokens = estimate_tokens(system_prompt)
    import json
    schema_chars = len(json.dumps(tool_registry.list_schemas()))
    tool_tokens = schema_chars // 4  # rough char-to-token ratio

    # The reply room is the request's max_tokens, the one rule /context and
    # the compactor use too (providers/output_caps.reply_room).
    reserved_output, _ = reply_room(
        prometheus_config, _model or "", local=bool(server_ctx), provider=provider,
        window=ctx_limit, window_measured=bool(server_ctx),
    )
    # overhead = system prompt + tools + output reserve + conversation buffer
    overhead = prompt_tokens + tool_tokens + reserved_output + 500
    max_doc_tokens = max(2000, ctx_limit - overhead)

    if doc_tokens > max_doc_tokens:
        char_limit = max_doc_tokens * 4
        text = text[:char_limit] + (
            f"\n\n[... truncated to fit context window "
            f"({max_doc_tokens} of {doc_tokens} tokens)]"
        )
        logger.info(
            "Truncated document from %d to ~%d tokens "
            "(context: %d, overhead: %d)",
            doc_tokens, max_doc_tokens, ctx_limit, overhead,
        )
    return text
