"""Phase 3 tests: SkillForge -> Bots declarative skills allowlist & per-bot confinement."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from prometheus.bots.crud import create_bot, detect_power_widening, update_bot
from prometheus.bots.manifest import (
    BotManifestError,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import _build_bot_profile, build_bot_loop_context
from prometheus.bots.runtime import BotRunGuard, BotSpendLedger
from prometheus.engine.tool_context import RUN_SESSION, bot_run_context
from prometheus.skills.loader import load_skill_registry
from prometheus.tools.base import ToolExecutionContext, ToolRegistry
from prometheus.tools.builtin.skill import SkillTool, SkillToolInput
from prometheus.tools.tool_search import ToolSearchTool, ToolSearchInput


def _manifest_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    ws = tmp_path / "bot_ws"
    ws.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "id": "ops-bot",
        "name": "Ops Bot",
        "soul": "Follow assigned procedures cleanly.",
        "profile": "coder",
        "workspace": str(ws),
        "exposure": "internal",
        "memory": "isolated",
        "model": {"backend": "local"},
    }
    doc.update(overrides)
    return doc


def _write_user_skill(cfg_dir: Path, filename: str, *, name: str, description: str, body: str, auto: bool = False) -> Path:
    target_dir = cfg_dir / "skills" / ("auto" if auto else "")
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / filename
    path.write_text(
        f"---\nname: {name}\ndescription: {description}\n---\n\n# {name}\n\n{body}\n",
        encoding="utf-8",
    )
    return path


def test_manifest_skills_validation_serialization_and_widening(tmp_path: Path) -> None:
    m_empty = parse_bot_manifest(_manifest_dict(tmp_path))
    assert m_empty.skills == ()
    assert m_empty.to_summary_dict()["skills"] == []
    assert "skills:" not in serialize_manifest_yaml(m_empty)

    m_with = parse_bot_manifest(
        _manifest_dict(tmp_path, skills=["triage-pr", "Triage-PR", "deploy-staging"])
    )
    # Deduplicated case-insensitively, preserving order.
    assert m_with.skills == ("triage-pr", "deploy-staging")
    assert m_with.to_summary_dict()["skills"] == ["triage-pr", "deploy-staging"]
    assert "skills:" in serialize_manifest_yaml(m_with)

    # Invalid values are refused.
    for bad in [
        "triage-pr",
        [""],
        ["../etc/passwd"],
        ["sub/skill"],
        ["bad\\name"],
        ["line1\nline2"],
        [f"skill-{i}" for i in range(65)],
    ]:
        with pytest.raises(BotManifestError):
            parse_bot_manifest(_manifest_dict(tmp_path, skills=bad))

    # Adding skills requires confirmation (widening); removing skills does not (tightening).
    assert any("skills added" in r for r in detect_power_widening(m_empty, m_with))
    assert detect_power_widening(m_with, m_empty) == []


def test_bot_profile_and_prompt_wire_assigned_skills(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_dir = tmp_path / "prom_cfg"
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    _write_user_skill(
        cfg_dir,
        "triage-pr.md",
        name="triage-pr",
        description="Review open pull requests and summarize blockers.",
        body="SECRET_STEP_BODY_SHOULD_NOT_BE_DUMPED_IN_SYSTEM_PROMPT",
        auto=True,
    )
    _write_user_skill(
        cfg_dir,
        "owner-private.md",
        name="owner-private",
        description="Owner personal banking checklist.",
        body="OWNER_PRIVATE_BODY",
    )

    m_no_skills = parse_bot_manifest(_manifest_dict(tmp_path, profile="coder"))
    prof_no = _build_bot_profile(m_no_skills)
    assert prof_no.tools is not None and "skill" not in prof_no.tools

    m_with_skills = parse_bot_manifest(
        _manifest_dict(tmp_path, profile="coder", skills=["triage-pr"])
    )
    prof_yes = _build_bot_profile(m_with_skills)
    assert prof_yes.tools is not None and "skill" in prof_yes.tools

    # Internet-facing bot with explicit skills also gets read-only skill tool (still within safe tools).
    m_public = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            exposure="internet-facing",
            profile="research",
            allowed_tools=["read_file", "web_search"],
            skills=["triage-pr"],
        )
    )
    prof_pub = _build_bot_profile(m_public)
    assert prof_pub.tools is not None and "skill" in prof_pub.tools
    assert "bash" not in prof_pub.tools

    # Prompt includes assigned skill name + description, NOT its body, and NEVER unassigned owner skills.
    from prometheus.engine.agent_loop import LoopContext

    class _FakeLocalProvider:
        provider_name = "local"
        base_url = "http://127.0.0.1:8080"

    base_ctx = LoopContext(
        provider=_FakeLocalProvider(),  # type: ignore[arg-type]
        model="local",
        system_prompt="base",
        max_tokens=1024,
    )
    bot_ctx = build_bot_loop_context(
        base_ctx,
        m_with_skills,
        session_id="bot:ops-bot:main",
        effective_max_turns=5,
        soul_text="Follow procedures.",
    )
    assert "Assigned skills" in bot_ctx.system_prompt
    assert "`triage-pr`: Review open pull requests and summarize blockers." in bot_ctx.system_prompt
    assert "SECRET_STEP_BODY_SHOULD_NOT_BE_DUMPED_IN_SYSTEM_PROMPT" not in bot_ctx.system_prompt
    assert "owner-private" not in bot_ctx.system_prompt
    assert "OWNER_PRIVATE_BODY" not in bot_ctx.system_prompt


@pytest.mark.asyncio
async def test_skill_tool_and_tool_search_enforce_per_bot_skill_confinement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_dir = tmp_path / "prom_cfg"
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(cfg_dir))
    _write_user_skill(
        cfg_dir,
        "deploy-staging.md",
        name="Deploy Staging",
        description="Deploy the staging service safely.",
        body="STEP_1_DEPLOY_STAGING",
        auto=True,
    )
    _write_user_skill(
        cfg_dir,
        "owner-taxes.md",
        name="owner-taxes",
        description="Private personal tax filing instructions.",
        body="CONFIDENTIAL_TAX_STEPS",
    )

    skill_tool = SkillTool()
    tool_ctx = ToolExecutionContext(cwd=tmp_path)

    # 1. Owner (non-bot) run can load any skill normally.
    owner_res = await skill_tool.execute(SkillToolInput(name="owner-taxes"), tool_ctx)
    assert owner_res.is_error is False
    assert "CONFIDENTIAL_TAX_STEPS" in owner_res.output

    # 2. Bot assigned only "deploy-staging" (stem match) can load it, CANNOT load owner-taxes,
    #    and error output NEVER leaks owner-taxes in "Available:".
    m_bot = parse_bot_manifest(_manifest_dict(tmp_path, skills=["deploy-staging"]))
    guard = BotRunGuard(spend_ledger=BotSpendLedger())

    async def _inside_bot(_sid: str, _mt: int) -> None:
        ok_by_stem = await skill_tool.execute(SkillToolInput(name="deploy-staging"), tool_ctx)
        assert ok_by_stem.is_error is False
        assert "STEP_1_DEPLOY_STAGING" in ok_by_stem.output

        ok_by_name = await skill_tool.execute(SkillToolInput(name="Deploy Staging"), tool_ctx)
        assert ok_by_name.is_error is False
        assert "STEP_1_DEPLOY_STAGING" in ok_by_name.output

        denied = await skill_tool.execute(SkillToolInput(name="owner-taxes"), tool_ctx)
        assert denied.is_error is True
        assert "CONFIDENTIAL_TAX_STEPS" not in denied.output
        assert "owner-taxes" in denied.output  # echoed requested name only
        assert "Available: deploy-staging" in denied.output
        assert "commit" not in denied.output  # unassigned builtins not leaked either

    await guard.run(m_bot, _inside_bot, unattended=True)

    # 3. ToolSearchTool inside a bot run hides unassigned skills across select, search, empty search, and closest,
    #    and strips host filesystem path from select results.
    reg = ToolRegistry()
    reg.register(skill_tool)
    ts = ToolSearchTool()
    ts.set_registry(reg)
    ts.set_skill_registry(load_skill_registry(tmp_path))

    with bot_run_context("ops-bot", allowed_skills=["deploy-staging"]):
        sel_ok = await ts.execute(ToolSearchInput(action="select", query="deploy-staging"), tool_ctx)
        assert sel_ok.is_error is False
        sel_data = json.loads(sel_ok.output)
        assert sel_data["name"] == "Deploy Staging"
        assert "path" not in sel_data  # never leak ~/.prometheus/skills/... path to bots

        sel_denied = await ts.execute(ToolSearchInput(action="select", query="owner-taxes"), tool_ctx)
        assert sel_denied.is_error is True
        assert "owner-taxes" not in json.loads(sel_denied.output).get("closest", [])

        empty_search = await ts.execute(ToolSearchInput(action="search", query=""), tool_ctx)
        empty_data = json.loads(empty_search.output)
        assert empty_data["skills"] == ["Deploy Staging"]

        tax_search = await ts.execute(ToolSearchInput(action="search", query="tax filing"), tool_ctx)
        assert "owner-taxes" not in tax_search.output

    # 4. Unguarded bot session (RUN_SESSION="bot:ops-bot:main" without RUN_BOT_SKILLS) fails closed.
    tok = RUN_SESSION.set("bot:ops-bot:main")
    try:
        res_unguarded = await skill_tool.execute(SkillToolInput(name="deploy-staging"), tool_ctx)
        assert res_unguarded.is_error is True
        assert "STEP_1_DEPLOY_STAGING" not in res_unguarded.output
    finally:
        RUN_SESSION.reset(tok)


def test_bots_routes_skills_roundtrip_and_widening_confirm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fastapi = pytest.importorskip("fastapi")
    testclient = pytest.importorskip("fastapi.testclient")
    from prometheus.web.bots_routes import register_bots_routes

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    bots_dir = tmp_path / "bots"
    create_bot(
        bots_dir,
        {
            "id": "skillbot",
            "name": "Skill Bot",
            "soul": "Run recorded skills.",
            "profile": "coder",
            "exposure": "internal",
            "memory": "isolated",
            "skills": ["commit"],
            "model": {"backend": "local"},
        },
    )

    app = fastapi.FastAPI()
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    r_list = client.get("/api/bots")
    assert r_list.status_code == 200
    assert r_list.json()["bots"][0]["skills"] == ["commit"]

    # Adding a new skill requires 409 confirm_token.
    r409 = client.put("/api/bots/skillbot", json={"skills": ["commit", "deploy-staging"]})
    assert r409.status_code == 409
    assert any("skills added" in r for r in r409.json()["reasons"])
    tok = r409.json()["confirm_token"]

    r_ok = client.put(
        "/api/bots/skillbot",
        json={"skills": ["commit", "deploy-staging"], "confirm": True, "confirm_token": tok},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["bot"]["skills"] == ["commit", "deploy-staging"]

    # Partial update preserves skills when omitted.
    updated, _ = update_bot(bots_dir, "skillbot", {"name": "Skill Bot v2"})
    assert updated.skills == ("commit", "deploy-staging")

    # Removing skills succeeds without confirm (tightening).
    r_rm = client.put("/api/bots/skillbot", json={"skills": []})
    assert r_rm.status_code == 200
    assert r_rm.json()["bot"]["skills"] == []
