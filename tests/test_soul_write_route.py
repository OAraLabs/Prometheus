"""``PUT /api/soul``: the owner edits or creates the persona (SOUL.md) every prompt carries.

THE RULE
--------
* Only the operator: the global token or an owner device. A scoped device is ``403 operator_only`` and changes
  nothing; no credential is a 401.
* A save must name the revision it read (``base_rev``, from ``GET /api/soul``). A stale one is ``409 conflict`` and
  writes nothing; ``""`` creates a SOUL.md that does not exist yet.
* The previous version is kept beside it (``SOUL.md.bak-<stamp>``; the daemon never deletes one), and the new text replaces the file
  atomically. A link at SOUL.md, or at a name the save creates, is refused and never written through.
* Every save and every refusal writes one security-audit row (``soul.update``) without the text.
* The agent's own floors still refuse a model-written write to SOUL.md: this route is the daemon writing for the owner.
"""

from __future__ import annotations

import hashlib
import os

import pytest

pytest.importorskip("fastapi")

from tests.support.device_world import World  # noqa: E402

OLD = "You are Prometheus. Be direct; never invent facts.\n"
NEW = "You are Prometheus. Be brief, warm and exact.\n"


def _rev(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


@pytest.fixture
def config_dir(tmp_path, monkeypatch):
    d = tmp_path / "prom-config"
    d.mkdir()
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(d))
    return d


@pytest.fixture
def w(tmp_path, config_dir) -> World:
    return World(tmp_path)


def _owner_header(w: World) -> dict:
    owner = w.devices.mint_owner("Beacon on this Mac", "macos", by="test")
    return {"Authorization": f"Bearer {owner['token']}"}


def _backups(d):
    return sorted(p.name for p in d.iterdir() if p.name.startswith("SOUL.md.bak-"))


def _audit_rows():
    from prometheus.config.paths import get_data_dir
    from prometheus.permissions.audit import AuditLogger

    return AuditLogger(get_data_dir()).query_recent(tool_name="soul.update")


# ── who may ─────────────────────────────────────────────────────────────────────────────────────────────────────

def test_an_owner_device_edits_the_persona_and_the_old_one_is_kept(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    hdr = _owner_header(w)
    got = w.client.get("/api/soul", headers=hdr).json()
    assert got["rev"] == _rev(OLD)
    r = w.client.put("/api/soul", headers=hdr, json={"content": NEW, "base_rev": got["rev"]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["changed"] is True and body["created"] is False and body["rev"] == _rev(NEW)
    assert body["takes_effect"] == "next_start"
    assert (config_dir / "SOUL.md").read_text() == NEW
    assert _backups(config_dir) == [body["backup"]]
    assert (config_dir / body["backup"]).read_text() == OLD
    assert oct((config_dir / body["backup"]).stat().st_mode & 0o777) == oct(0o600)
    assert w.client.get("/api/soul", headers=hdr).json()["content"] == NEW


def test_the_global_token_may_save(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    r = w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": _rev(OLD)})
    assert r.status_code == 200, r.text


def test_a_scoped_device_is_refused_and_nothing_changes(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    r = w.call("a", "PUT", "/api/soul", json={"content": NEW, "base_rev": _rev(OLD)})
    assert r.status_code == 403
    assert (config_dir / "SOUL.md").read_text() == OLD and _backups(config_dir) == []


def test_no_credential_is_a_401(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    r = w.client.put("/api/soul", json={"content": NEW, "base_rev": _rev(OLD)})
    assert r.status_code == 401
    assert (config_dir / "SOUL.md").read_text() == OLD


# ── create, conflicts, no-ops ──────────────────────────────────────────────────────────────────────────────────

def test_a_missing_soul_is_created_with_an_empty_base_rev(w, config_dir):
    r404 = w.call("op", "GET", "/api/soul")
    assert r404.status_code == 404 and r404.json()["rev"] == ""
    r = w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": ""})
    assert r.status_code == 200, r.text
    assert r.json()["created"] is True and r.json()["backup"] is None
    assert (config_dir / "SOUL.md").read_text() == NEW and _backups(config_dir) == []


def test_creating_over_an_existing_soul_is_a_conflict(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    r = w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": ""})
    assert r.status_code == 409 and r.json()["error"] == "conflict" and r.json()["rev"] == _rev(OLD)
    assert (config_dir / "SOUL.md").read_text() == OLD


def test_a_stale_save_is_refused_with_the_current_rev(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    first = w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": _rev(OLD)})
    assert first.status_code == 200
    stale = w.call("op", "PUT", "/api/soul", json={"content": "a third text\n", "base_rev": _rev(OLD)})
    assert stale.status_code == 409 and stale.json()["rev"] == _rev(NEW)
    assert (config_dir / "SOUL.md").read_text() == NEW


def test_unchanged_content_writes_nothing(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    r = w.call("op", "PUT", "/api/soul", json={"content": OLD, "base_rev": _rev(OLD)})
    assert r.status_code == 200 and r.json()["changed"] is False
    assert _backups(config_dir) == [] and _audit_rows() == []


@pytest.mark.parametrize("body", [
    {"content": NEW},
    {"base_rev": ""},
    {"content": 3, "base_rev": ""},
    {"content": NEW, "base_rev": "", "extra": 1},
    {"content": "a\x00b", "base_rev": ""},
])
def test_a_bad_body_is_a_400(w, config_dir, body):
    r = w.call("op", "PUT", "/api/soul", json=body)
    assert r.status_code == 400
    assert not (config_dir / "SOUL.md").exists()


def test_too_large_is_a_413_and_nothing_is_written(w, config_dir):
    from prometheus.web.server import SOUL_MAX_BYTES

    (config_dir / "SOUL.md").write_text(OLD)
    r = w.call("op", "PUT", "/api/soul", json={"content": "x" * (SOUL_MAX_BYTES + 1), "base_rev": _rev(OLD)})
    assert r.status_code == 413
    assert (config_dir / "SOUL.md").read_text() == OLD and _backups(config_dir) == []


# ── links and files ────────────────────────────────────────────────────────────────────────────────────────────

def test_a_soul_that_is_a_link_is_refused_and_its_target_untouched(w, config_dir, tmp_path):
    target = tmp_path / "elsewhere.txt"
    target.write_text("not yours\n")
    os.symlink(target, config_dir / "SOUL.md")
    r = w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": ""})
    assert r.status_code == 409 and r.json()["error"] == "not_a_regular_file"
    assert target.read_text() == "not yours\n" and (config_dir / "SOUL.md").is_symlink()


def test_a_link_planted_at_the_backup_name_is_never_written_through(config_dir, tmp_path):
    from prometheus.web.soul_routes import write_soul

    (config_dir / "SOUL.md").write_text(OLD)
    target = tmp_path / "victim.txt"
    target.write_text("untouched\n")
    fixed = 1_800_000_000.25
    os.symlink(target, config_dir / "SOUL.md.bak-20270115T080000250000Z")
    with pytest.raises(OSError):
        write_soul(config_dir, NEW, _rev(OLD), cap=1 << 20, now=lambda: fixed)
    assert target.read_text() == "untouched\n"
    assert (config_dir / "SOUL.md").read_text() == OLD


def test_every_backup_is_kept_and_planted_look_alikes_delete_nothing(config_dir):
    from prometheus.web.soul_routes import write_soul

    (config_dir / "SOUL.md").write_text("v0\n")
    for i in range(10):   # look-alikes a confined shell could create beside SOUL.md, stamped in the future
        (config_dir / f"SOUL.md.bak-9999123123595999999{i}Z").write_text("planted\n")
    t = [1_800_000_000.0]

    def now():
        t[0] += 1.5
        return t[0]

    made = []
    for i in range(1, 14):
        made.append(write_soul(config_dir, f"v{i}\n", _rev(f"v{i - 1}\n"), cap=1 << 20, now=now)["backup"])
    for i, name in enumerate(made):
        assert (config_dir / name).read_text() == f"v{i}\n"      # every real backup is still there
    assert len([p for p in config_dir.iterdir() if p.name.startswith("SOUL.md.bak-9999")]) == 10
    assert not [p for p in config_dir.iterdir() if p.name.endswith(".tmp")]


def test_a_failed_save_leaves_no_backup_and_the_file_unchanged(config_dir, monkeypatch):
    from prometheus.web import soul_routes

    (config_dir / "SOUL.md").write_text(OLD)

    def boom(*a, **kw):
        raise OSError("disk full")

    monkeypatch.setattr(soul_routes.os, "replace", boom)
    with pytest.raises(OSError):
        soul_routes.write_soul(config_dir, NEW, _rev(OLD), cap=1 << 20)
    assert (config_dir / "SOUL.md").read_text() == OLD
    assert _backups(config_dir) == []
    assert not [p for p in config_dir.iterdir() if p.name.endswith(".tmp")]


def test_the_mode_of_an_existing_soul_is_kept(w, config_dir):
    p = config_dir / "SOUL.md"
    p.write_text(OLD)
    p.chmod(0o640)
    assert w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": _rev(OLD)}).status_code == 200
    assert oct(p.stat().st_mode & 0o777) == oct(0o640)


# ── audit ──────────────────────────────────────────────────────────────────────────────────────────────────────

def test_a_save_and_a_refusal_each_write_one_audit_row_without_the_text(w, config_dir):
    (config_dir / "SOUL.md").write_text(OLD)
    w.call("op", "PUT", "/api/soul", json={"content": NEW, "base_rev": _rev(OLD)})
    w.call("op", "PUT", "/api/soul", json={"content": "stale\n", "base_rev": _rev(OLD)})
    rows = _audit_rows()
    assert len(rows) == 2
    decisions = sorted(str(r.decision) for r in rows)
    assert any("ALLOW" in d.upper() for d in decisions) and any("DENY" in d.upper() for d in decisions)
    blob = repr([vars(r) if hasattr(r, "__dict__") else r for r in rows])
    assert "brief, warm" not in blob and "stale" not in blob.replace("stale save", "")
    assert all(r.user_id for r in rows)


# ── the agent still cannot write it ────────────────────────────────────────────────────────────────────────────

def test_the_floors_still_protect_soul_from_a_model_written_write():
    from pathlib import Path

    repo = Path(__file__).resolve().parents[1]
    profile = (repo / "deploy" / "apparmor" / "prometheus-bash").read_text()
    assert "deny @{HOME}/.prometheus/{prometheus.yaml,SOUL.md,AGENTS.md,ANATOMY.md,MEMORY.md,USER.md} wl," in profile
    assert "deny @{HOME}/.prometheus/       w," in profile     # and no new entry beside it (the backups' folder)
    from prometheus.permissions.confinement import TRUSTED_FILES

    assert "SOUL.md" in TRUSTED_FILES   # the shell floors and the gate's file-tool question both read this list


def test_the_capability_is_advertised():
    from prometheus.web.ws_server import WebSocketBridge

    bridge = WebSocketBridge.__new__(WebSocketBridge)
    bridge.config = {}
    caps = WebSocketBridge._server_capabilities(bridge)
    assert "soul_write" in caps
