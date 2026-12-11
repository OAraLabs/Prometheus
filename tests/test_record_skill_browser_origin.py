"""A web page cannot upload a recording or approve a draft, and a leaked upload credential cannot fill the disk.

With auth off (`web.api_token: ""`) a multipart POST and a bodyless POST are "simple" browser requests: no
preflight, so the CORS allow-list never sees them. The routes refuse an Origin themselves.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.learning.skill_creator import SkillCreator  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402
from tests.test_api_live_upload import _events, _metadata  # noqa: E402

EXT = "e" * 32
EXT_OTHER = "f" * 32
EVIL = "https://evil.example"
UPLOAD = "/api/learning/live-upload"
TOKEN = "origin-test-" + secrets.token_hex(8)


def _upload(client: TestClient, origin: str | None = None, headers: dict | None = None):
    hdrs = dict(headers or {})
    if origin is not None:
        hdrs["Origin"] = origin
    return client.post(UPLOAD, headers=hdrs, data={
        "events": json.dumps(_events()), "metadata": json.dumps(_metadata())})


@pytest.fixture
def auth_off(tmp_path: Path):
    auto = tmp_path / "auto"
    auto.mkdir()
    store = DeviceStore(tmp_path / "devices.db")
    store.mint_uploader("recorder", EXT)
    cfg = {"web": {"api_token": "", "cors": {"allowed_origins": ["http://localhost:3000"]}},
           "learning": {"live_recorder": {"verify_steps": False}}}
    app = create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto), device_store=store)
    return TestClient(app), auto


def test_the_reviewers_chain_is_closed_with_auth_off(auth_off):
    """Page uploads, page accepts, skill appears in skills/auto/: now neither step works."""
    client, auto = auth_off
    up = _upload(client, EVIL)
    assert up.status_code == 400 and up.json()["error"] == "browser_not_allowed"
    # the owner's own app (no Origin) uploads; a page then cannot approve what is waiting
    draft_id = _upload(client).json()["draft_id"]
    for origin in (EVIL, "null", "http://localhost:3000", f"chrome-extension://{EXT}"):
        acc = client.post(f"/api/learning/skill-drafts/{draft_id}/accept", headers={"Origin": origin})
        assert acc.status_code == 400 and acc.json()["error"] == "browser_not_allowed", origin
        rej = client.post(f"/api/learning/skill-drafts/{draft_id}/reject", headers={"Origin": origin})
        assert rej.status_code == 400, origin
    assert not list(auto.glob("*.md"))
    assert draft_id in {d["draft_id"] for d in client.get("/api/learning/skill-drafts").json()["drafts"]}
    # no Origin: the owner's accept works exactly as before
    assert client.post(f"/api/learning/skill-drafts/{draft_id}/accept").status_code == 200
    assert len(list(auto.glob("*.md"))) == 1


def test_upload_origin_rule(auth_off):
    client, _ = auth_off
    assert _upload(client).status_code == 200                                    # no Origin: unchanged
    assert _upload(client, f"chrome-extension://{EXT}").status_code == 200       # a registered extension
    for origin in (EVIL, "null", "http://localhost:3000", f"chrome-extension://{EXT_OTHER}", ""):
        r = _upload(client, origin)
        assert r.status_code == 400 and r.json()["error"] == "browser_not_allowed", origin


def test_a_bodyless_accept_from_a_page_is_refused_even_for_a_guessed_id(auth_off):
    client, _ = auth_off
    r = client.post("/api/learning/skill-drafts/draft-1700000000-0123456789abcdef/accept", headers={"Origin": EVIL})
    assert r.status_code == 400


def test_draft_ids_have_64_random_bits(auth_off):
    client, _ = auth_off
    ids = {_upload(client).json()["draft_id"] for _ in range(3)}
    assert len(ids) == 3
    for draft_id in ids:
        assert len(draft_id.rsplit("-", 1)[1]) == 16


def test_pending_drafts_are_capped(tmp_path: Path):
    auto = tmp_path / "auto"
    auto.mkdir()
    cfg = {"web": {"api_token": ""}, "learning": {"live_recorder": {"verify_steps": False,
                                                                     "max_pending_drafts": 2}}}
    client = TestClient(create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto)))
    first = _upload(client)
    assert first.status_code == 200
    assert _upload(client).status_code == 200
    full = _upload(client)
    assert full.status_code == 429 and full.json()["error"] == "too_many_drafts"
    # the owner clears one and uploads work again
    assert client.post(f"/api/learning/skill-drafts/{first.json()['draft_id']}/reject").status_code == 200
    assert _upload(client).status_code == 200


def test_a_rejected_upload_keeps_no_archive(tmp_path: Path):
    import asyncio

    from prometheus.learning.live_recorder.service import LiveRecorderService
    from prometheus.learning.skill_drafts import SkillDraftStore

    auto = tmp_path / "auto"
    auto.mkdir()
    service = LiveRecorderService(SkillCreator(MagicMock(), auto_dir=auto), recordings_dir=tmp_path / "recordings",
                                  draft_store=SkillDraftStore(tmp_path / "drafts"))
    # a lone navigation fails the quality gate: rejected, and nothing of it is kept
    rejected = asyncio.run(service.handle_upload(_events()[:1], _metadata(), [b"\xff\xd8jpeg"]))
    assert rejected["status"] == "rejected"
    assert not (tmp_path / "recordings" / rejected["recording_id"]).exists()
    # one that becomes a draft keeps its archive as provenance
    ok = asyncio.run(service.handle_upload(_events(), _metadata(), [b"\xff\xd8jpeg"]))
    assert ok["status"] == "draft"
    assert (tmp_path / "recordings" / ok["recording_id"] / "events.json").exists()


def test_an_upload_only_caller_is_not_told_the_internal_error(tmp_path: Path, monkeypatch):
    from prometheus.learning.live_recorder.service import LiveRecorderService

    async def boom(self, events, metadata, screenshots=None):  # noqa: ANN001
        raise RuntimeError("secret internals /Users/someone/.prometheus/x")

    monkeypatch.setattr(LiveRecorderService, "handle_upload", boom)
    auto = tmp_path / "auto"
    auto.mkdir()
    store = DeviceStore(tmp_path / "devices.db")
    uploader = store.mint_uploader("recorder", EXT)
    cfg = {"web": {"api_token": TOKEN}, "learning": {"live_recorder": {"verify_steps": False}}}
    client = TestClient(create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto), device_store=store))
    mine = _upload(client, headers={"Authorization": f"Bearer {uploader['token']}"})
    assert mine.status_code == 502 and mine.json() == {"error": "processing failed"}
    owner = _upload(client, headers={"Authorization": f"Bearer {TOKEN}"})
    assert owner.status_code == 502 and "secret internals" in owner.json()["error"]


def test_simultaneous_uploads_cannot_overshoot_the_cap(tmp_path: Path, monkeypatch):
    import asyncio

    import httpx

    from prometheus.learning.live_recorder.service import LiveRecorderService

    async def slow(self, events, metadata, screenshots=None):  # noqa: ANN001
        await asyncio.sleep(0.3)                       # in flight long enough for the others to arrive
        return {"status": "error", "error": "stand-in"}

    monkeypatch.setattr(LiveRecorderService, "handle_upload", slow)
    auto = tmp_path / "auto"
    auto.mkdir()
    cfg = {"web": {"api_token": ""}, "learning": {"live_recorder": {"verify_steps": False,
                                                                     "max_pending_drafts": 2}}}
    app = create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://localhost") as c:
            data = {"events": json.dumps(_events()), "metadata": json.dumps(_metadata())}
            return await asyncio.gather(*[c.post(UPLOAD, data=data) for _ in range(6)])

    codes = sorted(r.status_code for r in asyncio.run(run()))
    assert codes == [429, 429, 429, 429, 502, 502]


def test_an_exception_while_processing_leaves_no_archive(tmp_path: Path):
    import asyncio

    from prometheus.learning.live_recorder.service import LiveRecorderService
    from prometheus.learning.skill_drafts import SkillDraftStore

    class Verifier:
        async def verify(self, *a, **k):  # noqa: ANN002, ANN003
            raise RuntimeError("provider down")

    auto = tmp_path / "auto"
    auto.mkdir()
    service = LiveRecorderService(SkillCreator(MagicMock(), auto_dir=auto), step_verifier=Verifier(),
                                  recordings_dir=tmp_path / "recordings",
                                  draft_store=SkillDraftStore(tmp_path / "drafts"))
    with pytest.raises(RuntimeError, match="provider down"):
        asyncio.run(service.handle_upload(_events(), _metadata(), [b"\xff\xd8jpeg"]))
    assert list((tmp_path / "recordings").glob("*")) == []


@pytest.mark.parametrize("bad", [0, -3, "25", True, None, 2.5])
def test_a_bad_cap_value_falls_back_to_25_never_off(tmp_path: Path, bad, caplog):
    auto = tmp_path / "auto"
    auto.mkdir()
    cfg = {"web": {"api_token": ""}, "learning": {"live_recorder": {"verify_steps": False,
                                                                     "max_pending_drafts": bad}}}
    client = TestClient(create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto)))
    codes = [_upload(client).status_code for _ in range(26)]
    assert codes[:25] == [200] * 25 and codes[25] == 429
    assert "max_pending_drafts" in caplog.text


def test_rejecting_a_recordings_draft_removes_its_archive(tmp_path: Path):
    from prometheus.config.paths import get_data_dir

    auto = tmp_path / "auto"
    auto.mkdir()
    cfg = {"web": {"api_token": ""}, "learning": {"live_recorder": {"verify_steps": False}}}
    client = TestClient(create_app(cfg, skill_creator=SkillCreator(MagicMock(), auto_dir=auto)))
    kept, gone = _upload(client).json(), _upload(client).json()
    recordings = get_data_dir() / "recordings"
    assert (recordings / gone["recording_id"]).is_dir() and (recordings / kept["recording_id"]).is_dir()
    assert client.post(f"/api/learning/skill-drafts/{gone['draft_id']}/reject").status_code == 200
    assert not (recordings / gone["recording_id"]).exists()
    assert (recordings / kept["recording_id"] / "events.json").exists()     # another recording is untouched


def test_discard_archive_removes_only_a_well_formed_recording_folder(tmp_path: Path):
    from prometheus.learning.live_recorder.service import LiveRecorderService

    rec = tmp_path / "recordings"
    service = LiveRecorderService(SkillCreator(MagicMock(), auto_dir=tmp_path), recordings_dir=rec)
    (rec / "rec-1700000000-0123456789abcdef").mkdir(parents=True)
    (rec / "notes").mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (rec / "rec-1700000000-1234").symlink_to(outside, target_is_directory=True)
    for bad in ("notes", "../outside", "rec-1700000000-1234", None, 7, "rec-1700000000-0123456789abcdef/.."):
        service.discard_archive(bad)
    assert (rec / "notes").is_dir() and outside.is_dir() and (rec / "rec-1700000000-1234").is_symlink()
    service.discard_archive("rec-1700000000-0123456789abcdef")
    assert not (rec / "rec-1700000000-0123456789abcdef").exists()
