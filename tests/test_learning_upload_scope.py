"""Scoped learning-upload device pairing & enforcement tests."""

from __future__ import annotations

import argparse
import base64
import secrets

import pytest

pytest.importorskip("fastapi")
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey
from fastapi.testclient import TestClient

from prometheus.cli.pair import add_pair_subparser, run_pair_command
from prometheus.config import instance_key, pair_seal
from prometheus.config.api_token import verify_token
from prometheus.config.device_store import SCOPE_LEARNING_UPLOAD, DeviceStore
from prometheus.web.server import create_app
from prometheus.web.ws_server import WebSocketBridge

GLOBAL = "learning-scope-global-" + secrets.token_hex(8)


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))


def _make_app(tmp_path):
    devices = DeviceStore(tmp_path / "devices.db")
    app = create_app({"web": {"api_token": GLOBAL}}, device_store=devices)
    return devices, TestClient(app, client=("127.0.0.1", 50123))


def test_device_store_mint_scoped_and_guardrails(tmp_path):
    devices = DeviceStore(tmp_path / "devices.db")
    minted = devices.mint_scoped("Chrome Skill Recorder", "other", scope="learning-upload", by="test")
    assert minted["scope"] == SCOPE_LEARNING_UPLOAD
    assert devices.device_scope(minted["id"]) == SCOPE_LEARNING_UPLOAD
    assert devices.device_scopes() == {minted["id"]: SCOPE_LEARNING_UPLOAD}

    identity = verify_token(minted["token"], GLOBAL, devices)
    assert identity is not None
    assert identity.scope == SCOPE_LEARNING_UPLOAD
    assert identity.is_operator is False
    assert identity.is_global is False

    # Cannot promote a narrowly scoped device to computer use or person
    with pytest.raises(ValueError, match="narrowly scoped"):
        devices.set_computer(minted["id"], True, by="test")
    with pytest.raises(ValueError, match="narrowly scoped"):
        devices.set_person(minted["id"], True, by="test")

    # Revoking clears live scope and rejects token
    assert devices.revoke(minted["id"]) is True
    assert devices.device_scope(minted["id"]) is None
    assert verify_token(minted["token"], GLOBAL, devices) is None


def test_learning_upload_device_routes_and_isolation(tmp_path):
    devices, client = _make_app(tmp_path)
    other = devices.mint("Phone", "ios")

    # Global token mints a learning_upload device via POST /api/devices
    resp = client.post(
        "/api/devices",
        headers={"Authorization": f"Bearer {GLOBAL}"},
        json={"name": "OAra Skill Recorder", "platform": "other", "scope": "learning-upload"},
    )
    assert resp.status_code == 201
    minted = resp.json()
    assert minted["scope"] == SCOPE_LEARNING_UPLOAD
    hdrs = {"Authorization": f"Bearer {minted['token']}"}

    # Refuses invalid scope or combining owner + scope
    bad = client.post(
        "/api/devices",
        headers={"Authorization": f"Bearer {GLOBAL}"},
        json={"name": "Bad", "platform": "other", "scope": "all"},
    )
    assert bad.status_code == 400
    bad_owner = client.post(
        "/api/devices",
        headers={"Authorization": f"Bearer {GLOBAL}"},
        json={"name": "BadOwner", "platform": "macos", "owner": True, "scope": "learning_upload"},
    )
    assert bad_owner.status_code == 400

    # Allowed: GET /api/devices (sees ONLY itself, with scope + is_self)
    me = client.get("/api/devices", headers=hdrs)
    assert me.status_code == 200
    rows = me.json()
    assert len(rows) == 1
    assert rows[0]["id"] == minted["id"]
    assert rows[0]["is_self"] is True
    assert rows[0]["scope"] == SCOPE_LEARNING_UPLOAD

    # Allowed: POST /api/learning/live-upload passes the auth gate (empty body -> 400, not 401/403)
    up = client.post("/api/learning/live-upload", headers=hdrs)
    assert up.status_code == 400

    # Denied (403 scope_denied): chat, sessions, status, config, video-ingest, approvals, cron, /v1
    for method, path in (
        ("GET", "/api/status"),
        ("GET", "/api/sessions"),
        ("POST", "/api/chat"),
        ("POST", "/api/chat/send"),
        ("GET", "/api/approvals"),
        ("GET", "/api/config"),
        ("GET", "/api/skills"),
        ("POST", "/api/learning/video-ingest"),
        ("GET", "/api/learning/skill-drafts"),
        ("POST", "/api/cron"),
        ("POST", "/v1/chat/completions"),
    ):
        r = client.request(method, path, headers=hdrs, json={} if method != "GET" else None)
        assert r.status_code == 403 and r.json().get("error") == "scope_denied", (method, path, r.status_code, r.text)

    # Denied: cannot revoke another device
    del_other = client.delete(f"/api/devices/{other['id']}", headers=hdrs)
    assert del_other.status_code in (401, 403)

    # Allowed: can revoke itself
    del_self = client.delete(f"/api/devices/{minted['id']}", headers=hdrs)
    assert del_self.status_code == 200
    assert client.get("/api/devices", headers=hdrs).status_code == 401


def test_websocket_rejects_learning_upload_scoped_device(tmp_path):
    devices = DeviceStore(tmp_path / "devices.db")
    minted = devices.mint_scoped("Chrome Recorder", "other", scope=SCOPE_LEARNING_UPLOAD, by="test")
    bridge = WebSocketBridge(api_token=GLOBAL, device_store=devices)
    identity, reason, _ = bridge._auth_decision(f'{{"type": "auth", "token": "{minted["token"]}"}}')
    assert identity is None
    assert "learning_upload" in reason


def test_pair_request_approve_with_learning_upload_scope(tmp_path):
    instance_key.ensure_instance_key()
    devices, client = _make_app(tmp_path)
    priv = X25519PrivateKey.generate()
    pub_raw = priv.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    pub_b64 = base64.urlsafe_b64encode(pub_raw).rstrip(b"=").decode("ascii")

    created = client.post(
        "/api/pair/requests",
        json={"device_name": "Skill Recorder", "platform": "other", "public_key": pub_b64},
    )
    assert created.status_code == 201
    req_data = created.json()

    approved = client.post(
        f"/api/pair/requests/{req_data['request_id']}/approve",
        headers={"Authorization": f"Bearer {GLOBAL}"},
        json={"match_code": req_data["match_code"], "scope": "learning-upload"},
    )
    assert approved.status_code == 200
    assert approved.json()["scope"] == SCOPE_LEARNING_UPLOAD

    polled = client.get(
        f"/api/pair/requests/{req_data['request_id']}",
        headers={"X-Pairing-Secret": req_data["poll_secret"]},
    )
    assert polled.status_code == 200
    sealed = polled.json()["sealed"]
    opened = pair_seal.unseal_token(
        private_key=priv, request_id=req_data["request_id"], sealed=sealed
    )
    assert opened["scope"] == SCOPE_LEARNING_UPLOAD
    tok_hdrs = {"Authorization": f"Bearer {opened['token']}"}
    assert client.get("/api/devices", headers=tok_hdrs).status_code == 200
    assert client.post("/api/learning/live-upload", headers=tok_hdrs).status_code == 400
    assert client.get("/api/sessions", headers=tok_hdrs).status_code == 403


def test_cli_pair_scope_learning_upload_and_tty_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_API_TOKEN", GLOBAL)
    devices, client = _make_app(tmp_path)

    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd")
    add_pair_subparser(sub)

    # Refuses non-TTY so token cannot leak into logs/transcripts
    args = parser.parse_args(["pair", "--scope", "learning-upload", "--name", "My Chrome"])
    lines: list[str] = []
    rc = run_pair_command(args, client=client, out=lines.append, interactive=False)
    assert rc == 1
    assert any("terminal" in line for line in lines)
    assert devices.list_devices() == []

    # Succeeds on interactive TTY and mints a learning_upload-scoped device
    lines.clear()
    rc = run_pair_command(args, client=client, out=lines.append, interactive=True)
    assert rc == 0
    output = "\n".join(lines)
    assert "learning_upload" in output
    assert "POST /api/learning/live-upload" in output
    enrolled = devices.list_devices()
    assert len(enrolled) == 1
    assert enrolled[0].name == "My Chrome"
    assert devices.device_scope(enrolled[0].id) == SCOPE_LEARNING_UPLOAD
