"""LiveRecorderService — orchestrates the record-a-skill pipeline.

Upload (events + screenshots) -> deterministic processing -> quality gate
-> optional model step-verification -> SKILL.md synthesis -> persistence
through ``SkillCreator.persist_skill_content()``. Every upload is archived
under ``~/.prometheus/data/recordings/<id>/`` (events, screenshots,
extracted actions, gate + verification results) for provenance and future
flywheel use.

Trust policy: a recording is never served on its own. The quality gate and
the step verifier decide whether it is worth keeping (the verifier is
advisory unless it reports ``poor`` quality with critical issues), and what
passes is staged as a DRAFT in ``skills/drafts/``. Only the owner's Accept
(``POST /api/learning/skill-drafts/{id}/accept``) writes it to
``skills/auto/`` and reloads the registry: the text of the recorded pages
ends up in the skill, so a person reads it first. Vision-derived skills
(phase 2) take the same road.
"""

from __future__ import annotations

import json
import logging
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from prometheus.config.paths import get_data_dir
from prometheus.learning.live_recorder.event_processor import process_events
from prometheus.learning.live_recorder.event_to_actions import events_to_actions
from prometheus.learning.live_recorder.quality_gate import gate_actions
from prometheus.learning.live_recorder.step_verifier import StepVerifier
from prometheus.learning.live_recorder.synthesizer import build_skill_content

if TYPE_CHECKING:
    from prometheus.learning.cua_trace import CuaTraceConfig
    from prometheus.learning.skill_creator import SkillCreator

log = logging.getLogger(__name__)

_RECORDINGS_DIR_NAME = "recordings"
# A recording id as handle_upload makes it (the older 4-digit form included): nothing else names a folder to remove.
_RECORDING_ID = re.compile(r"rec-[0-9]{1,20}-(?:[0-9a-f]{16}|[0-9]{4})")


class LiveRecorderService:
    """Turn uploaded browser traces into persisted auto-skills.

    Args:
        skill_creator: The daemon's SkillCreator — THE write path for
            machine-generated skills (validation, no-overwrite,
            ``skill_created`` signal).
        step_verifier: Optional model-backed reviewer. ``None`` disables
            verification entirely (config ``learning.live_recorder.verify_steps``).
        skill_registry: Optional live SkillRegistry; when present,
            ``reload_user_skills()`` is called after a successful persist so
            the running agent picks the skill up without a restart.
        recordings_dir: Override the provenance archive location.
        draft_store: The ``SkillDraftStore`` recordings are staged in
            (default: the one under the config dir).
    """

    def __init__(
        self,
        skill_creator: SkillCreator,
        *,
        step_verifier: StepVerifier | None = None,
        skill_registry: Any | None = None,
        recordings_dir: Path | None = None,
        cua_trace_config: CuaTraceConfig | None = None,
        draft_store: Any | None = None,
    ) -> None:
        self._skill_creator = skill_creator
        self._draft_store = draft_store
        self._step_verifier = step_verifier
        self._skill_registry = skill_registry
        self._recordings_dir = recordings_dir or (get_data_dir() / _RECORDINGS_DIR_NAME)
        self._cua_trace_config = cua_trace_config

    async def persist_content(
        self,
        content: str,
        *,
        trigger: str,
        on_collision: str = "suffix",
        replaced: list[tuple[Path, Path]] | None = None,
    ) -> Path | None:
        """Persist finished skill markdown through the standard auto-skill path.

        Wraps ``SkillCreator.persist_skill_content`` and reloads the live
        SkillRegistry on success. Used by the upload pipeline below and by
        the skill-drafts accept flow (vision-derived skills approved in
        Beacon land through the exact same write path), which passes
        ``on_collision="refuse"`` or ``"replace"`` — see the write path.
        """
        skill_path = await self._skill_creator.persist_skill_content(
            content, trigger=trigger, on_collision=on_collision, replaced=replaced)
        if skill_path is not None:
            self._reload_registry()
        return skill_path

    async def handle_upload(
        self,
        events: list[dict[str, Any]],
        metadata: dict[str, Any],
        screenshots: list[bytes] | None = None,
    ) -> dict[str, Any]:
        """Run the full pipeline on one uploaded recording.

        Returns a JSON-serializable result dict. ``status`` is one of:
        ``draft`` (staged in ``skills/drafts/``; the owner's Accept makes it
        a skill), ``rejected`` (quality gate or verifier refused it), or ``error``
        (pipeline failure).
        """
        # Random, so two uploads in the same second never share a folder: a failed or rejected upload removes its
        # own folder, and must never remove another recording's.
        recording_id = f"rec-{int(time.time())}-{secrets.token_hex(8)}"
        rec_dir = self._recordings_dir / recording_id
        try:
            result = await self._process_upload(events, metadata, screenshots, recording_id, rec_dir)
        except BaseException:
            # Whatever failed (the step verifier, a provider, a cancelled request): no draft exists, so the
            # archive of this upload does not stay behind.
            self._discard(rec_dir)
            raise
        if result.get("status") != "draft":
            self._discard(rec_dir)      # rejected or failed: nothing would ever read it, and it can be ~32 MB
        return result

    async def _process_upload(
        self,
        events: list[dict[str, Any]],
        metadata: dict[str, Any],
        screenshots: list[bytes] | None,
        recording_id: str,
        rec_dir: Path,
    ) -> dict[str, Any]:
        screenshots = screenshots or []

        norm_meta = _normalize_metadata(metadata, event_count=len(events))
        screenshot_paths = self._archive_upload(rec_dir, events, norm_meta, screenshots)

        processed = process_events(events, screenshots=screenshot_paths)
        if not processed.get("success"):
            return {"status": "error", "error": processed.get("error", "event processing failed"),
                    "recording_id": recording_id}

        actions_data = events_to_actions(processed)
        if not actions_data.get("success"):
            return {"status": "error", "error": actions_data.get("error", "action mapping failed"),
                    "recording_id": recording_id}

        actions = actions_data["actions"]
        parameters = actions_data["parameters"]
        self._write_json(rec_dir / "actions.json", {"actions": actions, "parameters": parameters})
        if self._cua_trace_config is not None and self._cua_trace_config.enabled is True:
            try:
                from prometheus.learning.cua_trace import (
                    build_cua_trace_from_live_recording,
                    prune_expired_cua_traces,
                    write_cua_trace_jsonl,
                )

                cua_root = self._cua_trace_config.resolved_root_dir()
                cua_steps = build_cua_trace_from_live_recording(
                    recording_id,
                    actions,
                    screenshot_paths,
                    norm_meta,
                    base_dir=self._recordings_dir.parent,
                    capture_screenshots=self._cua_trace_config.capture_screenshots,
                )
                write_cua_trace_jsonl(cua_steps, cua_root / f"{recording_id}.jsonl")
                prune_expired_cua_traces(
                    cua_root,
                    retention_days=self._cua_trace_config.retention_days,
                )
            except Exception as exc:  # noqa: BLE001 — archive enrichment must never break skill creation
                log.debug("Live recorder: cua-trace/1 export skipped for %s: %s", recording_id, exc)

        # Deterministic quality gate — authoritative
        gate = gate_actions(actions, parameters)
        self._write_json(rec_dir / "quality_gate.json", gate.to_dict())
        if gate.overall == "fail":
            log.info("Live recorder: quality gate rejected recording %s (%d/%d checks failed)",
                     recording_id, gate.failed, gate.total)
            return {
                "status": "rejected",
                "reason": "quality_gate",
                "quality_gate": gate.to_dict(),
                "recording_id": recording_id,
            }

        # Model step verification — advisory unless clearly poor
        verification = None
        if self._step_verifier is not None:
            result = await self._step_verifier.verify(actions, parameters, norm_meta)
            verification = result.to_dict()
            self._write_json(rec_dir / "verification.json", verification)
            if result.overall_quality == "poor" and result.critical_count > 0:
                log.info("Live recorder: step verifier rejected recording %s (%d critical issues)",
                         recording_id, result.critical_count)
                return {
                    "status": "rejected",
                    "reason": "step_verifier",
                    "quality_gate": gate.to_dict(),
                    "verification": verification,
                    "recording_id": recording_id,
                }

        draft = build_skill_content(actions, parameters, norm_meta)

        trigger = f"browser recording of {norm_meta.get('start_url') or 'unknown site'} ({recording_id})"
        # A recording is staged, never served: nothing here writes skills/auto/ or touches the registry.
        # The scanner and the name check run now, so a recording the write path would refuse is refused here.
        if not self._skill_creator.screen_content(draft.content, trigger=trigger):
            return {
                "status": "error",
                "error": "skill persistence rejected the generated content",
                "recording_id": recording_id,
            }
        store = self._draft_store
        if store is None:
            from prometheus.learning.skill_drafts import SkillDraftStore

            store = self._draft_store = SkillDraftStore()
        sidecar = store.create(
            draft.content,
            source="record_a_skill",
            provenance={
                "recording_id": recording_id,
                "start_url": norm_meta.get("start_url"),
                "trigger": trigger[:200],
                "quality_gate": gate.to_dict(),
                "verification": verification,
                "step_count": draft.step_count,
                "parameter_count": draft.parameter_count,
            },
        )
        log.info("Live recorder: recording %s staged as draft %s, waiting for the owner",
                 recording_id, sidecar["draft_id"])
        return {
            "status": "draft",
            "reason": "owner_approval_required",
            "draft_id": sidecar["draft_id"],
            "skill_name": sidecar.get("name"),
            "title": draft.title,
            "description": draft.description,
            "step_count": draft.step_count,
            "parameter_count": draft.parameter_count,
            "quality_gate": gate.to_dict(),
            "verification": verification,
            "recording_id": recording_id,
        }

    # ------------------------------------------------------------------

    def _archive_upload(
        self,
        rec_dir: Path,
        events: list[dict[str, Any]],
        metadata: dict[str, Any],
        screenshots: list[bytes],
    ) -> dict[int, str]:
        """Write the raw upload to the provenance archive. Best-effort."""
        screenshot_paths: dict[int, str] = {}
        try:
            shots_dir = rec_dir / "screenshots"
            shots_dir.mkdir(parents=True, exist_ok=True)
            self._write_json(rec_dir / "events.json", events)
            self._write_json(rec_dir / "metadata.json", metadata)
            for i, blob in enumerate(screenshots):
                path = shots_dir / f"{i}.jpg"
                path.write_bytes(blob)
                screenshot_paths[i] = str(path)
        except OSError:
            log.warning("Live recorder: failed to archive recording to %s", rec_dir, exc_info=True)
        return screenshot_paths

    def discard_archive(self, recording_id: object) -> None:
        """Remove the archive of a recording whose draft the owner rejected: nothing will read it again.

        Only a well-formed recording id names a folder, and only a real folder directly under the recordings
        directory (not a link) is removed.
        """
        if not isinstance(recording_id, str) or not _RECORDING_ID.fullmatch(recording_id):
            return
        rec_dir = self._recordings_dir / recording_id
        if rec_dir.is_symlink() or not rec_dir.is_dir():
            return
        self._discard(rec_dir)

    @staticmethod
    def _discard(rec_dir: Path) -> None:
        """Remove the archive of an upload that produced no draft.

        A rejected or failed recording is not kept: nothing would ever read it, and it can be ~32 MB (a leaked
        upload credential could otherwise fill the disk with rejected uploads). A recording that became a draft
        keeps its archive as provenance.
        """
        try:
            shutil.rmtree(rec_dir)
        except FileNotFoundError:
            pass
        except OSError:
            log.warning("Live recorder: could not remove the archive of a rejected upload %s", rec_dir,
                        exc_info=True)

    @staticmethod
    def _write_json(path: Path, data: Any) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except OSError:
            log.warning("Live recorder: failed to write %s", path, exc_info=True)

    def _reload_registry(self) -> None:
        """Ask the live SkillRegistry to re-scan skills/auto/ (pull-based reload)."""
        if self._skill_registry is None:
            return
        try:
            reload_fn = getattr(self._skill_registry, "reload_user_skills", None)
            if callable(reload_fn):
                reload_fn()
                log.info("Live recorder: skill registry reloaded")
        except Exception:
            log.warning("Live recorder: skill registry reload failed", exc_info=True)


def _normalize_metadata(metadata: dict[str, Any], *, event_count: int) -> dict[str, Any]:
    """Map extension camelCase metadata to the pipeline's snake_case fields."""
    duration_ms = metadata.get("duration") or 0
    return {
        "start_url": metadata.get("startUrl") or metadata.get("start_url") or "",
        "duration_seconds": int(round(duration_ms / 1000)) if duration_ms else
        int(metadata.get("duration_seconds") or 0),
        "event_count": event_count,
        "extension_version": metadata.get("extensionVersion") or metadata.get("extension_version") or "unknown",
        "captured_at": metadata.get("capturedAt") or metadata.get("captured_at") or "",
        "title": metadata.get("title") or "",
        "app": metadata.get("app") or "",
        "description": metadata.get("description") or "",
        "source": "live_dom_recording",
    }
