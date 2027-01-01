"""VisionTool — describe images via multimodal LLM or preprocessor.

Intentional non-tool: subclasses :class:`BaseTool` for its
``execute(arguments, context)`` interface, but is **not** registered with
the agent's :class:`ToolRegistry`. It is invoked directly as a utility
class by gateways that handle inbound media:

  - ``src/prometheus/gateway/telegram.py`` (``_describe_image``) — converts
    inbound Telegram photo attachments to text before the agent sees them.
  - ``src/prometheus/web/ws_server.py`` — same role for the WebSocket
    surface.

Why utility-only instead of agent-callable: the agent doesn't typically
hold raw image paths, and the existing gateway pipeline preprocesses
images into the agent's context. Registering it as well would just add a
second path with no caller. See ``docs/audits/ORPHAN-TOOLS-AUDIT.md``
(Phase 1) for the audit that classified this as INTENTIONAL-NON-TOOL.

If a future workflow needs the agent to invoke vision directly (e.g.
"describe this screenshot I just produced"), register via
``prometheus.tools.registration.try_register`` in
``src/prometheus/__main__.py``.

Donor pattern: NousResearch/hermes-agent tools/vision_tools.py.
Adapted for Prometheus: uses ModelProvider, BaseTool interface, base64 encoding.
"""

from __future__ import annotations

import base64
import logging
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from prometheus.tools.base import BaseTool, ToolExecutionContext, ToolResult

logger = logging.getLogger(__name__)

# Magic bytes for image MIME detection
_MAGIC_BYTES: list[tuple[bytes, str]] = [
    (b"\x89PNG", "image/png"),
    (b"\xff\xd8\xff", "image/jpeg"),
    (b"GIF8", "image/gif"),
    (b"RIFF", "image/webp"),  # RIFF....WEBP
    (b"BM", "image/bmp"),
]


def _detect_mime(data: bytes) -> str:
    """Detect image MIME type from magic bytes."""
    for magic, mime in _MAGIC_BYTES:
        if data[:len(magic)] == magic:
            # RIFF could be WAV or WEBP — check for WEBP marker
            if magic == b"RIFF" and data[8:12] != b"WEBP":
                continue
            return mime
    return "image/jpeg"  # default fallback


def _image_to_base64_data_url(path: str) -> str:
    """Read image file and return a data: URL."""
    data = Path(path).read_bytes()
    mime = _detect_mime(data)
    b64 = base64.b64encode(data).decode("ascii")
    return f"data:{mime};base64,{b64}"


#: What a server says when the model it serves takes no pictures: vLLM (a text-only model; pictures switched off),
#: llama.cpp without an mmproj, Ollama, and hosted OpenAI-compatible APIs.
_TAKES_NO_PICTURES = (
    "not a multimodal model",
    "at most 0 image",
    "image input is not supported",
    "missing data required for image input",
    "does not support images",
    "does not support image input",
    "image_url is only supported by",
    "unknown variant `image_url`",
)


def _refused_the_picture(exc: BaseException) -> bool:
    """Did the server refuse because its model takes no pictures (and not for some other reason)?"""
    said = str(exc)
    try:
        said += exc.response.text  # type: ignore[attr-defined]  # httpx.HTTPStatusError: the body says why
    except Exception:  # noqa: BLE001 - no response, or a body nobody read
        pass
    said = said.lower()
    return any(phrase in said for phrase in _TAKES_NO_PICTURES)


class VisionInput(BaseModel):
    image_path: str = Field(description="Local file path to the image")
    question: str = Field(
        default="Describe this image in detail.",
        description="Question or prompt about the image",
    )


class VisionTool(BaseTool):
    """Analyze an image and return a text description.

    Routes through the model provider. If the model supports multimodal input,
    the image is sent as a base64 content block. Otherwise returns an error
    suggesting a multimodal model.
    """

    name = "vision_analyze"
    description = (
        "Analyze an image file and answer questions about it. "
        "Accepts a local file path to the image."
    )
    input_model = VisionInput

    async def execute(self, arguments: VisionInput, context: ToolExecutionContext) -> ToolResult:
        path = Path(arguments.image_path)
        if not path.is_file():
            return ToolResult(output=f"Image not found: {arguments.image_path}", is_error=True)

        try:
            data_url = _image_to_base64_data_url(str(path))
        except Exception as exc:
            return ToolResult(output=f"Failed to read image: {exc}", is_error=True)

        from prometheus.engine.tool_context import (
            BotBudgetMeterUnavailableError,
            is_bot_run_context,
            wrap_provider_for_bot_budget,
        )

        try:
            provider = wrap_provider_for_bot_budget(context.metadata.get("provider"))
        except BotBudgetMeterUnavailableError as exc:
            return ToolResult(
                output=f"Vision refused: {exc}",
                is_error=True,
            )
        if provider is None:
            return ToolResult(
                output=f"Image at {path.name}: {path.stat().st_size} bytes. "
                f"No provider available for vision analysis.",
                is_error=True,
            )
        if is_bot_run_context() and not getattr(provider, "_is_bot_budget_proxy", False):
            return ToolResult(
                output="Vision refused: bot budget meter unavailable",
                is_error=True,
            )

        try:
            from prometheus.providers.base import ApiMessageRequest, ApiMessageCompleteEvent

            messages_payload: list[Any]
            if getattr(provider, "takes_openai_messages", True) is False:
                # Claude: the block the apps' pictures arrive in, which its provider writes in Anthropic's form.
                from prometheus.engine.messages import ConversationMessage, TextBlock
                from prometheus.gateway.image_prep import prepare_image_block

                block = prepare_image_block(path)
                if block is None:
                    return ToolResult(output=f"Image at {path.name} is not a PNG, JPEG, GIF or WebP.", is_error=True)
                messages_payload = [ConversationMessage(
                    role="user", content=[TextBlock(text=arguments.question), block])]
            else:
                messages_payload = [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": arguments.question},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }]

            request = ApiMessageRequest(
                # The chat's own model. Empty is the provider's default, and Ollama has none: it refuses the request.
                model=context.metadata.get("model") or "",
                messages=messages_payload,
                system_prompt="You are analyzing an image. Be detailed and accurate.",
                max_tokens=2000,
                suppress_tools=True,
                tool_choice="none",
                side_call=True,
            )

            # Through the envelope (WP-X.21 T11): the request passes unchanged,
            # and the call leaves a usage row, which it never did.
            from prometheus.learning.llm_envelope import LLMCallEnvelope
            from prometheus.telemetry.tracker import get_telemetry_handle

            envelope = LLMCallEnvelope("vision", telemetry=get_telemetry_handle())
            # The model's text arrives TWICE by contract: as ApiTextDeltaEvent chunks, then
            # again as the whole message on the terminal ApiMessageCompleteEvent. Appending
            # both doubled every description, glued end to end with no separator. Read the
            # deltas (the briefing job's rule: llama_cpp even emits a recovery delta for
            # exactly this reason) and fall back to the complete event only when a provider
            # streamed none.
            deltas: list[str] = []
            final_text = ""
            async for event in envelope.stream(provider=provider, request=request,
                                               operation="describe_image"):
                if isinstance(event, ApiMessageCompleteEvent):
                    final_text = event.message.text or ""
                elif hasattr(event, "text"):
                    deltas.append(event.text)

            description = ("".join(deltas) or final_text).strip()
            if not description:
                return ToolResult(
                    output=f"Image received ({path.name}, {path.stat().st_size} bytes) "
                    f"but model returned no description. The model may not support vision.",
                    # An error: as a result it was handed on as the picture's description.
                    is_error=True,
                )
            return ToolResult(output=description)

        except Exception as exc:
            logger.warning("Vision analysis failed: %s", exc)
            return ToolResult(
                output=f"Image at {path.name} ({path.stat().st_size} bytes). "
                f"Vision analysis unavailable: {exc}",
                is_error=True,
                metadata={"takes_no_pictures": _refused_the_picture(exc)},
            )

    def is_read_only(self, arguments: BaseModel) -> bool:
        return True
