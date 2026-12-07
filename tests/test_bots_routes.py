"""Tests for owner-only /api/bots REST roster routes (WP-X.48)."""

from __future__ import annotations

from pathlib import Path

import pytest

from prometheus.bots import BotRegistry, BotSpendLedger
from prometheus.config.device_store import DeviceStore
from prometheus.engine import pause as _pause
from prometheus.permissions.approval_queue import ApprovalQueue
from prometheus.permissions.checker import Grant, SecurityGate


def _write_bot_yaml(bots_dir: Path, bot_id: str, *, exposure: str = "internal", memory: str = "isolated", deployment: str = "light") -> Path:
    bots_dir.mkdir(parents=True, exist_ok=True)
    ws = bots_dir / f"ws-{bot_id}"
    ws.mkdir(parents=True, exist_ok=True)
    soul = ws / "SOUL.md"
    soul.write_text(f"# {bot_id}\nHelpful bot.\n", encoding="utf-8")
    p = bots_dir / f"{bot_id}.yaml"
    p.write_text(
        f"""
id: {bot_id}
name: "{bot_id.title()} Bot"
soul: "{soul}"
profile: default
workspace: "{ws}"
deployment: {deployment}
exposure: {exposure}
memory: {memory}
model:
  backend: anthropic
  plan: api
  model: claude-sonnet-4-6
limits:
  spend_daily_usd: 10.0
  max_turns_per_run: 12
extra_critical:
  tools:
    - web_post
routines:
  - id: daily-digest
    schedule: "0 9 * * *"
    prompt: "Compile digest"
    enabled: true
""",
        encoding="utf-8",
    )
    return p


def test_bots_routes_operator_only_roster_spend_and_bot_scoped_grant_revocation(tmp_path: Path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    bots_dir = tmp_path / "bots"
    _write_bot_yaml(bots_dir, "curator", exposure="internet-facing", memory="isolated", deployment="light")
    _write_bot_yaml(bots_dir, "ops-heavy", exposure="internal", memory="read_main", deployment="heavy")
    # Invalid manifest (internet-facing + read_main violates B-3) -> surfaces in errors, does not crash!
    (bots_dir / "broken.yaml").write_text(
        f"""
id: broken
name: Broken
soul: "{bots_dir}/ws-curator/SOUL.md"
profile: default
workspace: "{bots_dir}/ws-curator"
exposure: internet-facing
memory: read_main
model:
  backend: anthropic
  plan: api
""",
        encoding="utf-8",
    )

    api_token = "test-bots-owner-token-1234567890"
    cfg = {"web": {"api_token": api_token}}
    store = DeviceStore(tmp_path / "devices.db")
    scoped_dev = store.mint("scoped-phone", "ios")

    gate = SecurityGate()
    owner_grant = Grant(kind="tool", value="read_file", tool_name="read_file", scope="session", bot_id=None)
    curator_grant = Grant(kind="tool", value="web_fetch", tool_name="web_fetch", scope="session", bot_id="curator")
    heavy_grant = Grant(kind="tool", value="read_file", tool_name="read_file", scope="session", bot_id="ops-heavy")
    gate.add_grant(owner_grant)
    gate.add_grant(curator_grant)
    gate.add_grant(heavy_grant)

    app = create_app(cfg, device_store=store, approval_queue=ApprovalQueue(security_gate=gate))
    app.state.bot_registry = BotRegistry(bots_dir=bots_dir, config=cfg)
    ledger = BotSpendLedger()
    ledger.record_spend("curator", 2.5)
    app.state.bot_spend_ledger = ledger

    client = TestClient(app)
    op_hdr = {"Authorization": f"Bearer {api_token}"}
    scoped_hdr = {"Authorization": f"Bearer {scoped_dev['token']}"}

    # 1. Scoped (non-owner) device is refused 403 on all /api/bots routes.
    for method, path in (
        ("GET", "/api/bots"),
        ("POST", "/api/bots/reload"),
        ("GET", "/api/bots/curator"),
        ("DELETE", "/api/bots/curator/grants"),
    ):
        r_denied = client.request(method, path, headers=scoped_hdr)
        assert r_denied.status_code == 403, f"expected 403 for scoped {method} {path}, got {r_denied.status_code}"

    # 2. Owner lists bots, sees spend, isolation flags, grant counts, and validation error for broken.yaml.
    r_list = client.get("/api/bots", headers=op_hdr)
    assert r_list.status_code == 200, r_list.text
    body = r_list.json()
    ids = [b["id"] for b in body["bots"]]
    assert ids == ["curator", "ops-heavy"]
    assert any("broken.yaml" in k for k in body["errors"])
    curator_row = next(b for b in body["bots"] if b["id"] == "curator")
    assert curator_row["deployment"] == "light"
    assert curator_row["exposure"] == "internet-facing"
    assert curator_row["can_read_main_memory"] is False
    assert curator_row["can_write_main_memory"] is False
    assert curator_row["spent_today_usd"] == 2.5
    assert curator_row["remaining_usd"] == 7.5
    assert curator_row["grants_count"] == 1
    assert curator_row["extra_critical"]["tools"] == ["web_post"]

    # 3. Inspect single bot returns ONLY that bot's scoped grants (never owner or other bots' grants!).
    r_one = client.get("/api/bots/curator", headers=op_hdr)
    assert r_one.status_code == 200
    assert len(r_one.json()["grants"]) == 1
    assert r_one.json()["grants"][0]["bot_id"] == "curator"
    assert r_one.json()["grants"][0]["id"] == curator_grant.grant_id

    # Invalid / unknown bot_id -> 400 / 404.
    assert client.get("/api/bots/Bad!Id", headers=op_hdr).status_code == 400
    assert client.get("/api/bots/nonexistent", headers=op_hdr).status_code == 404

    # 4. DELETE /api/bots/curator/grants revokes ONLY curator's grant; owner & ops-heavy grants survive!
    r_rev = client.delete("/api/bots/curator/grants", headers=op_hdr)
    assert r_rev.status_code == 200
    assert r_rev.json()["revoked_count"] == 1
    assert r_rev.json()["revoked_ids"] == [curator_grant.grant_id]
    remaining_ids = {g.grant_id for g in gate.list_grants()}
    assert owner_grant.grant_id in remaining_ids
    assert heavy_grant.grant_id in remaining_ids
    assert curator_grant.grant_id not in remaining_ids

    # 5. Pause Everything reflects in /api/bots paused flag.
    prev_pause = _pause._installed
    pstate = _pause.PauseState(tmp_path / "pause_bots.json")
    pstate.pause(by="owner", reason="freeze")
    _pause._installed = pstate
    try:
        r_paused = client.post("/api/bots/reload", headers=op_hdr)
        assert r_paused.status_code == 200
        assert r_paused.json()["paused"] is True
        assert all(b["paused"] is True for b in r_paused.json()["bots"])
    finally:
        _pause._installed = prev_pause

    store.close()


def test_bots_routes_empty_dir_creates_nothing_and_revokes_orphaned_grants(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    cfg_dir = tmp_path / "cfg"
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))

    api_token = "test-bots-owner-token-empty-987654"
    gate = SecurityGate()
    orphan = Grant(kind="tool", value="web_fetch", tool_name="web_fetch", scope="session", bot_id="deleted-bot")
    owner = Grant(kind="tool", value="read_file", tool_name="read_file", scope="session", bot_id=None)
    gate.add_grant(orphan)
    gate.add_grant(owner)
    app = create_app({"web": {"api_token": api_token}}, approval_queue=ApprovalQueue(security_gate=gate))

    client = TestClient(app)
    hdr = {"Authorization": f"Bearer {api_token}"}

    # Missing bots dir returns empty roster without creating ~/.prometheus/bots.
    r = client.get("/api/bots", headers=hdr)
    assert r.status_code == 200
    assert r.json()["bots"] == []
    assert r.json()["errors"] == {}
    assert not (cfg_dir / "bots").exists()

    # Orphaned grants for a removed bot manifest are still revocable.
    r_rev = client.delete("/api/bots/deleted-bot/grants", headers=hdr)
    assert r_rev.status_code == 200
    assert r_rev.json()["revoked_count"] == 1
    assert r_rev.json()["revoked_ids"] == [orphan.grant_id]
    assert [g.grant_id for g in gate.list_grants()] == [owner.grant_id]

    # Once neither manifest nor grants exist, DELETE returns 404.
    assert client.delete("/api/bots/deleted-bot/grants", headers=hdr).status_code == 404


def test_bots_routes_r1_security_hardening(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Regression suite for R1: strict bot_id validation, caller matrix, live config reload,
    no prompt/base_url/soul leak, and symlink-outside-bots_dir refusal."""
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from prometheus.web.server import create_app

    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))

    bots_dir = tmp_path / "bots"
    _write_bot_yaml(bots_dir, "curator", exposure="internal", memory="isolated", deployment="light")

    # Symlink resolving outside bots_dir must be refused in errors (never loaded).
    outside_yaml = tmp_path / "outside.yaml"
    outside_yaml.write_text("id: outside\nname: Outside\n", encoding="utf-8")
    (bots_dir / "escape.yaml").symlink_to(outside_yaml)

    api_token = "test-bots-r1-owner-token-123456"
    cfg: dict[str, object] = {
        "web": {"api_token": api_token},
        "blackboard": {"routes": {"enabled": True}},
    }
    store = DeviceStore(tmp_path / "devices.db")
    marked_dev = store.mint("marked-tablet", "ios")
    store.set_computer(marked_dev["id"], True, by="owner")

    gate = SecurityGate()
    curator_grant = Grant(kind="tool", value="web_fetch", tool_name="web_fetch", scope="session", bot_id="curator")
    gate.add_grant(curator_grant)

    app = create_app(cfg, device_store=store, approval_queue=ApprovalQueue(security_gate=gate))
    app.state.bot_registry = BotRegistry(bots_dir=bots_dir, config=cfg)

    client = TestClient(app)
    op_hdr = {"Authorization": f"Bearer {api_token}"}
    marked_hdr = {"Authorization": f"Bearer {marked_dev['token']}"}

    # Mint a blackboard pillar token so we prove pillars are also refused 403 on /api/bots*.
    r_mint = client.post("/api/blackboard/pillars", headers=op_hdr, json={"name": "r1-test-pillar"})
    assert r_mint.status_code == 201, r_mint.text
    pillar_hdr = {"Authorization": f"Bearer {r_mint.json()['pillar']['token']}"}

    routes = (
        ("GET", "/api/bots"),
        ("POST", "/api/bots/reload"),
        ("GET", "/api/bots/curator"),
        ("DELETE", "/api/bots/curator/grants"),
    )
    # 1. Unauthenticated -> 401; computer-use-marked scoped device & pillar:blackboard -> 403.
    for method, path in routes:
        assert client.request(method, path).status_code == 401
        assert client.request(method, path, headers=marked_hdr).status_code == 403
        assert client.request(method, path, headers=pillar_hdr).status_code == 403

    # 2. Crafted bot_id values MUST be rejected 400 (no silent strip/lower normalization!).
    for bad_id in ("CURATOR", "%20curator%20", "curator%0a", "curator%09", "curator-", "curator_", "None"):
        assert client.get(f"/api/bots/{bad_id}", headers=op_hdr).status_code == 400, bad_id
        assert client.delete(f"/api/bots/{bad_id}/grants", headers=op_hdr).status_code == 400, bad_id
    # curator's grant must still be intact after all crafted DELETE attempts.
    assert [g.grant_id for g in gate.list_grants()] == [curator_grant.grant_id]

    # 3. Payload never exposes routine prompts, model base_url, or soul path/text;
    #    symlink outside bots_dir appears in errors, never in bots.
    r_list = client.get("/api/bots", headers=op_hdr)
    assert r_list.status_code == 200
    body = r_list.json()
    assert [b["id"] for b in body["bots"]] == ["curator"]
    assert any("escape.yaml" in k for k in body["errors"])
    bot_obj = body["bots"][0]
    assert "soul" not in bot_obj
    assert "base_url" not in bot_obj["model"]
    assert all("prompt" not in r for r in bot_obj["routines"])

    # 4. Runtime config update (newly denying curator's workspace) takes effect on reload!
    cfg["security"] = {"denied_paths": [str(bots_dir / "ws-curator")]}
    r_reloaded = client.post("/api/bots/reload", headers=op_hdr)
    assert r_reloaded.status_code == 200
    reloaded_body = r_reloaded.json()
    assert reloaded_body["bots"] == []
    assert any("curator.yaml" in k for k in reloaded_body["errors"])

    store.close()
