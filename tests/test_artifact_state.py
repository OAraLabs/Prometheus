"""Tests for interactive artifact persistent state & version history."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from prometheus.web.artifact_state import (
    MAX_STATE_BYTES,
    MAX_STATE_KEYS,
    MAX_VERSIONS_PER_ARTIFACT,
    ArtifactStateError,
    ArtifactStateStore,
)
from prometheus.web.artifacts import resolve_artifact_entry, scan_artifacts, state_key_for_relpath
from prometheus.web.route_access import OPERATOR_ONLY, is_scoped_allowed, is_upload_only_allowed


def test_state_key_is_stable_across_content_updates(tmp_path: Path) -> None:
    outbox = tmp_path / "files"
    outbox.mkdir()
    page = outbox / "tracker.html"
    page.write_text("<h1>v1</h1>", encoding="utf-8")
    first = scan_artifacts(outbox)[0]

    page.write_text("<h1>v2 with new content</h1>", encoding="utf-8")
    second = scan_artifacts(outbox)[0]

    assert first["id"] != second["id"]
    assert first["state_key"] == second["state_key"]
    assert first["state_key"] == state_key_for_relpath("tracker.html")
    # resolve_artifact_entry accepts both current content id and stable state_key
    assert resolve_artifact_entry(outbox, str(second["id"])) is not None
    assert resolve_artifact_entry(outbox, str(first["state_key"])) is not None


def test_state_store_roundtrip_and_limits(tmp_path: Path) -> None:
    store = ArtifactStateStore(tmp_path / "data")
    sk = state_key_for_relpath("board.html")

    empty = store.get_state(sk)
    assert empty["version"] == 0
    assert empty["data"] == {}

    r1 = store.set_key(sk, "tasks", [{"id": 1, "done": True}])
    assert r1["ok"] is True
    assert r1["version"] == 1
    assert store.get_state(sk)["data"]["tasks"] == [{"id": 1, "done": True}]

    # File permissions are 0600 inside 0700 dir on POSIX
    if os.name == "posix":
        assert (store.state_dir.stat().st_mode & 0o777) == 0o700
        assert ((store.state_dir / f"{sk}.json").stat().st_mode & 0o777) == 0o600

    # Delete key
    r2 = store.delete_key(sk, "tasks")
    assert r2["deleted"] is True
    assert store.get_state(sk)["data"] == {}

    # Clear state
    store.set_key(sk, "a", 1)
    store.set_key(sk, "b", 2)
    store.clear_state(sk)
    assert store.get_state(sk)["data"] == {}


def test_state_store_rejects_bad_keys_and_oversize(tmp_path: Path) -> None:
    store = ArtifactStateStore(tmp_path / "data")
    sk = state_key_for_relpath("calc.html")

    for bad in ("", "../escape", "a/b", "has space", "__proto__", "constructor", "prototype", "x" * 129):
        with pytest.raises(ArtifactStateError) as exc:
            store.set_key(sk, bad, 1)
        assert exc.value.status == 400

    with pytest.raises(ArtifactStateError) as exc:
        store.set_key(sk, "huge", "x" * (MAX_STATE_BYTES + 100))
    assert exc.value.status == 413

    for i in range(MAX_STATE_KEYS):
        store.set_key(sk, f"k{i}", i)
    with pytest.raises(ArtifactStateError) as exc:
        store.set_key(sk, "overflow", 1)
    assert exc.value.status == 413


def test_versions_snapshot_list_and_restore(tmp_path: Path) -> None:
    outbox = tmp_path / "files"
    outbox.mkdir()
    page = outbox / "deck.html"
    store = ArtifactStateStore(tmp_path / "data")
    sk = state_key_for_relpath("deck.html")

    page.write_text("<h1>Slide v1</h1>", encoding="utf-8")
    v1_id = str(scan_artifacts(outbox)[0]["id"])
    v1_list = store.list_versions(sk, v1_id, page)
    assert len(v1_list) == 1
    assert v1_list[0]["current"] is True

    page.write_text("<h1>Slide v2</h1>", encoding="utf-8")
    v2_id = str(scan_artifacts(outbox)[0]["id"])
    v2_list = store.list_versions(sk, v2_id, page)
    assert len(v2_list) == 2
    assert v2_list[0]["version_id"] == v1_id and v2_list[0]["current"] is False
    assert v2_list[1]["version_id"] == v2_id and v2_list[1]["current"] is True

    # Restore v1 back onto disk
    res = store.restore_version(sk, v1_id, page)
    assert res["ok"] is True
    assert res["new_id"] == v1_id
    assert page.read_text(encoding="utf-8") == "<h1>Slide v1</h1>"
    # v2 is still preserved as a snapshot so restore is reversible
    assert store.read_version(sk, v2_id) == b"<h1>Slide v2</h1>"


def test_versions_cap_prunes_oldest(tmp_path: Path) -> None:
    outbox = tmp_path / "files"
    outbox.mkdir()
    page = outbox / "many.html"
    store = ArtifactStateStore(tmp_path / "data")
    sk = state_key_for_relpath("many.html")

    for i in range(MAX_VERSIONS_PER_ARTIFACT + 5):
        page.write_text(f"<p>rev {i}</p>", encoding="utf-8")
        store.record_snapshot(sk, page)

    last_id = str(scan_artifacts(outbox)[0]["id"])
    versions = store.list_versions(sk, last_id, page)
    assert len(versions) == MAX_VERSIONS_PER_ARTIFACT


def test_routes_registered_operator_only() -> None:
    expected = [
        ("GET", "/api/artifacts/{artifact_id}/state"),
        ("PUT", "/api/artifacts/{artifact_id}/state/{key}"),
        ("DELETE", "/api/artifacts/{artifact_id}/state/{key}"),
        ("DELETE", "/api/artifacts/{artifact_id}/state"),
        ("GET", "/api/artifacts/{artifact_id}/versions"),
        ("GET", "/api/artifacts/{artifact_id}/versions/{version_id}"),
        ("POST", "/api/artifacts/{artifact_id}/versions/{version_id}/restore"),
    ]
    for pair in expected:
        assert pair in OPERATOR_ONLY
        assert not is_scoped_allowed(pair[0], pair[1].replace("{artifact_id}", "a" * 16).replace("{key}", "k").replace("{version_id}", "b" * 16))
        assert not is_upload_only_allowed(pair[0], pair[1].replace("{artifact_id}", "a" * 16).replace("{key}", "k").replace("{version_id}", "b" * 16))


def test_artifact_state_and_version_http_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    outbox = tmp_path / "cfg" / "files"
    outbox.mkdir(parents=True)
    page = outbox / "app.html"
    page.write_text("<h1>Version 1</h1>", encoding="utf-8")

    from prometheus.web.server import create_app

    app = create_app(config={})
    client = TestClient(app)

    listing = client.get("/api/artifacts")
    assert listing.status_code == 200
    art = listing.json()["artifacts"][0]
    v1_id = art["id"]
    state_key = art["state_key"]

    # State CRUD
    r_get0 = client.get(f"/api/artifacts/{v1_id}/state")
    assert r_get0.status_code == 200
    assert r_get0.json()["data"] == {}

    r_put = client.put(f"/api/artifacts/{v1_id}/state/count", json={"value": 42})
    assert r_put.status_code == 200
    assert r_put.json()["version"] == 1

    # Record v1 via versions listing, then update file to v2
    r_v1 = client.get(f"/api/artifacts/{v1_id}/versions")
    assert r_v1.status_code == 200
    assert len(r_v1.json()["versions"]) == 1

    page.write_text("<h1>Version 2</h1>", encoding="utf-8")
    v2_id = client.get("/api/artifacts").json()["artifacts"][0]["id"]
    assert v2_id != v1_id

    # State survives v1 -> v2 update under new content id AND under state_key, and records name/path!
    state_v2 = client.get(f"/api/artifacts/{v2_id}/state").json()
    assert state_v2["data"] == {"count": 42}
    assert state_v2["name"] == "app.html"
    assert state_v2["path"] == "app.html"
    assert client.get(f"/api/artifacts/{state_key}/state").json()["data"] == {"count": 42}

    # Versions list now has v1 and v2; can read v1 bytes and restore v1
    r_v2 = client.get(f"/api/artifacts/{v2_id}/versions")
    assert r_v2.status_code == 200
    assert len(r_v2.json()["versions"]) == 2

    r_bytes = client.get(f"/api/artifacts/{v2_id}/versions/{v1_id}")
    assert r_bytes.status_code == 200
    assert r_bytes.content == b"<h1>Version 1</h1>"

    r_restore = client.post(f"/api/artifacts/{v2_id}/versions/{v1_id}/restore")
    assert r_restore.status_code == 200
    assert r_restore.json()["new_id"] == v1_id
    assert page.read_text(encoding="utf-8") == "<h1>Version 1</h1>"

    # Delete key & unknown artifact 404
    assert client.delete(f"/api/artifacts/{v1_id}/state/count").status_code == 200
    assert client.get(f"/api/artifacts/{v1_id}/state").json()["data"] == {}
    assert client.get("/api/artifacts/0000000000000000/state").status_code == 404
