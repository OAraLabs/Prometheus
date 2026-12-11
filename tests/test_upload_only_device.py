"""An upload-only device (the browser extension's credential) uploads a recording and does nothing else."""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.api_token import verify_token  # noqa: E402
from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.learning.skill_creator import SkillCreator  # noqa: E402
from prometheus.web import route_access  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402
from tests.test_api_live_upload import _events, _metadata  # noqa: E402

GLOBAL = "upload-only-global-" + secrets.token_hex(8)
EXT = "c" * 32


@pytest.fixture
def world(tmp_path: Path):
    auto = tmp_path / "auto"
    auto.mkdir()
    store = DeviceStore(tmp_path / "devices.db")
    app = create_app({"learning": {"live_recorder": {"verify_steps": False}}, "web": {"api_token": GLOBAL}},
                     skill_creator=SkillCreator(MagicMock(), auto_dir=auto), device_store=store)
    client = TestClient(app)
    minted = client.post("/api/devices", json={"name": "recorder", "upload_only": True, "extension_id": EXT},
                         headers={"Authorization": f"Bearer {GLOBAL}"})
    assert minted.status_code == 201, minted.text
    return client, store, minted.json(), auto


def _bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _upload(client: TestClient, token: str):
    return client.post("/api/learning/live-upload", headers=_bearer(token), data={
        "events": json.dumps(_events()), "metadata": json.dumps(_metadata())})


def test_mint_requires_the_global_token_and_a_valid_extension_id(world):
    client, store, minted, _ = world
    assert minted["extension_id"] == EXT and minted["token"]
    body = {"name": "x", "upload_only": True, "extension_id": "d" * 32}
    # not by the upload-only device itself, nor by an ordinary one
    assert client.post("/api/devices", json=body, headers=_bearer(minted["token"])).status_code in (401, 403)
    ordinary = store.mint("phone", "ios")
    assert client.post("/api/devices", json=body, headers=_bearer(ordinary["token"])).status_code in (401, 403)
    for bad in ("", "short", "A" * 32, "z" * 32, "a" * 33):
        r = client.post("/api/devices", headers=_bearer(GLOBAL),
                        json={"name": "x", "upload_only": True, "extension_id": bad})
        assert r.status_code == 400, bad
    r = client.post("/api/devices", headers=_bearer(GLOBAL),
                    json={"name": "x", "upload_only": True, "owner": True, "extension_id": "d" * 32})
    assert r.status_code == 400
    r = client.post("/api/devices", headers=_bearer(GLOBAL), json={"name": "x", "upload_only": "yes"})
    assert r.status_code == 400


def test_it_uploads_and_the_result_is_a_draft_not_an_active_skill(world):
    client, _, minted, auto = world
    resp = _upload(client, minted["token"])
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["status"] == "draft"
    assert not list(auto.glob("*.md"))                       # nothing active was created with this token
    skills = client.get("/api/skills", headers=_bearer(GLOBAL)).json()
    assert body["skill_name"] not in {s["name"] for s in skills}


@pytest.mark.parametrize("method, path", [
    ("GET", "/api/skills"), ("GET", "/api/status"), ("GET", "/api/devices"),
    ("POST", "/api/chat"), ("POST", "/api/chat/send"), ("GET", "/api/sessions"), ("POST", "/api/sessions"),
    ("GET", "/api/learning/skill-drafts"), ("POST", "/api/learning/skill-drafts/draft-1-abcd/accept"),
    ("POST", "/api/learning/skill-drafts/draft-1-abcd/reject"), ("POST", "/api/learning/video-ingest"),
    ("GET", "/api/approvals"), ("POST", "/api/devices"), ("GET", "/api/config"), ("GET", "/api/pause"),
    ("GET", "/api/events/recent"), ("POST", "/v1/chat/completions"),
])
def test_everything_else_is_refused_even_a_chat_clients_routes(world, method, path):
    client, _, minted, _ = world
    r = client.request(method, path, headers=_bearer(minted["token"]), json={})
    assert r.status_code == 403, (method, path, r.status_code)
    assert r.json()["error"] == "upload_only"


def test_the_one_door_is_the_upload_route_and_it_exists():
    assert route_access.UPLOAD_ONLY_ALLOWED == {("POST", "/api/learning/live-upload")}
    app = create_app({"web": {"api_token": "t"}})
    registered = {(m, r.path) for r in app.routes for m in getattr(r, "methods", None) or ()}
    assert set(route_access.UPLOAD_ONLY_ALLOWED) <= registered
    assert not route_access.is_upload_only_allowed("GET", "/api/learning/live-upload")
    assert not route_access.is_upload_only_allowed("POST", "/api/learning/live-upload/x")


def test_an_ordinary_scoped_device_still_cannot_upload(world):
    client, store, _, _ = world
    ordinary = store.mint("phone", "ios")
    assert _upload(client, ordinary["token"]).status_code == 403


def test_identity_flags_come_from_the_registry_only(world):
    _, store, minted, _ = world
    ident = verify_token(minted["token"], GLOBAL, store)
    assert ident is not None and ident.upload_only and not ident.is_operator
    ordinary = verify_token(store.mint("phone", "ios")["token"], GLOBAL, store)
    assert ordinary is not None and not ordinary.upload_only


def test_revoked_device_is_refused(world):
    client, store, minted, _ = world
    assert store.revoke(minted["id"])
    assert _upload(client, minted["token"]).status_code == 401
    assert store.uploader_extension_ids() == set()


def test_listing_shows_the_flag_to_the_operator(world):
    client, _, minted, _ = world
    rows = client.get("/api/devices", headers=_bearer(GLOBAL)).json()
    [row] = [r for r in rows if r["id"] == minted["id"]]
    assert row["upload_only"] is True and row["extension_id"] == EXT


def test_the_websocket_refuses_it(world):
    from prometheus.web.ws_server import WebSocketBridge

    _, store, minted, _ = world
    bridge = WebSocketBridge(config={"web": {"api_token": GLOBAL}}, device_store=store)
    bridge._api_token = GLOBAL
    frame = json.dumps({"type": "auth", "token": minted["token"]})
    identity, reason, _ = bridge._auth_decision(frame)
    assert identity is None and "upload" in reason
    ordinary = store.mint("phone", "ios")
    ok, _, _ = bridge._auth_decision(json.dumps({"type": "auth", "token": ordinary["token"]}))
    assert ok is not None
