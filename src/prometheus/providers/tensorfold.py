"""TensorFoldProvider — OpenAI-compatible local provider with startup auto-detection.

TensorFold (ashhart/TensorFold, tensorfold.dev) serves local checkpoints on
Apple Silicon (Metal) and NVIDIA GPUs (CUDA) over an OpenAI-compatible API
at ``http://127.0.0.1:8080/v1`` by default.

Inherits the streaming/chat wire implementation from :class:`OpenAICompatProvider`
and adds the three local-engine startup probes consumed by ``daemon.py``,
``__main__.py``, ``daily_briefing.py``, and ``setup_wizard.py``:

* :meth:`detect_loaded_model` — discovers the served model from ``GET /v1/models``
  (including model swaps after restarting ``tensorfold serve``),
* :meth:`detect_context_size` — reads ``context_length`` / ``max_model_len``,
* :meth:`detect_vision` — reads ``capabilities.vision``.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx

from prometheus.user_agent import with_user_agent
from prometheus.providers.openai_compat import OpenAICompatProvider, models_url
from prometheus.providers.openrouter_attribution import with_openrouter_attribution

log = logging.getLogger(__name__)


class TensorFoldProvider(OpenAICompatProvider):
    """Local TensorFold inference server provider."""

    # Local engine: keep Prometheus's Model Adapter Layer active for tool-call
    # validation and repair (same posture as LlamaCppProvider and OllamaProvider).
    api_enforced_structure: bool = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("provider_name", "tensorfold")
        super().__init__(*args, **kwargs)
        self.detected_model: str | None = None

    def _probe_headers(self) -> dict[str, str]:
        """Optional Bearer header for probes when an explicit key is configured."""
        from prometheus.providers.registry import LOCAL_PLACEHOLDER_BEARER

        try:
            token = self._resolve_bearer()
        except ValueError:
            return {}
        if not token or token == LOCAL_PLACEHOLDER_BEARER:
            return {}
        return {"Authorization": f"Bearer {token}"}

    async def _fetch_models(self) -> list[dict[str, Any]]:
        url = models_url(self._base_url)
        async with httpx.AsyncClient(timeout=10.0, headers=with_user_agent(with_openrouter_attribution(url, self._probe_headers()))) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            data = (resp.json() or {}).get("data") or []
            return [m for m in data if isinstance(m, dict)]

    def _select_entry(self, entries: list[dict[str, Any]]) -> dict[str, Any] | None:
        if not entries:
            return None
        target = self.detected_model or (self._model if self._model not in ("", "auto") else "")
        if target:
            for entry in entries:
                if str(entry.get("id") or "") == target:
                    return entry
        return entries[0]

    async def detect_loaded_model(self) -> str | None:
        """Query ``GET /v1/models`` to discover the model currently served.

        Logs transitions only (first detection at INFO, swaps at WARNING,
        unchanged at DEBUG) so periodic identity probing stays quiet.
        """
        try:
            entries = await self._fetch_models()
            if entries:
                served = str(entries[0].get("id") or "") or None
                if served:
                    previous = self.detected_model
                    self.detected_model = served
                    if not self._model or self._model == "auto" or (previous and self._model == previous):
                        self._model = served
                    if previous is None:
                        log.info("Detected loaded TensorFold model: %s", served)
                    elif previous != served:
                        log.warning(
                            "SERVED MODEL CHANGED (TensorFold): %s -> %s",
                            previous,
                            served,
                        )
                    else:
                        log.debug("TensorFold served model unchanged: %s", served)
                    return served
        except Exception as exc:
            log.debug("Could not detect TensorFold model from %s: %s", self._base_url, exc)
        return None

    async def detect_context_size(self) -> int | None:
        """Query ``GET /v1/models`` for the served model's context window."""
        try:
            entry = self._select_entry(await self._fetch_models())
            if entry is not None:
                raw_ctx = entry.get("context_length") or entry.get("max_model_len")
                if isinstance(raw_ctx, int) and not isinstance(raw_ctx, bool) and raw_ctx > 0:
                    return raw_ctx
        except Exception as exc:
            log.debug("Could not detect TensorFold context size from %s: %s", self._base_url, exc)
        return None

    async def detect_vision(self) -> bool:
        """Query ``GET /v1/models`` for ``capabilities.vision`` on the served model."""
        try:
            said = await self._ask_vision()
            if said is not None:
                self.supports_vision = self.can_see = said
        except Exception as exc:
            log.debug("Could not detect TensorFold vision from %s: %s", self._base_url, exc)
        return self.supports_vision

    async def _ask_vision(self) -> bool | None:
        entry = self._select_entry(await self._fetch_models())
        caps = entry.get("capabilities") if entry is not None else None
        return bool(caps.get("vision")) if isinstance(caps, dict) and "vision" in caps else None

    async def can_see_now(self) -> bool | None:
        if self.can_see is False:
            try:
                said = await self._ask_vision()
                self.can_see = False if said is None else said
            except Exception as exc:
                log.debug("Could not check TensorFold vision again (%s)", exc)
        return self.can_see

    def picture_refused(self) -> None:
        self.can_see = False
