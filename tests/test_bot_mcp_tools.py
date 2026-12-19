"""Tests for per-bot ``mcp_tools`` scoping (Phase 1A: Connectors for Bots)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from prometheus.bots.crud import create_bot, detect_power_widening, update_bot
from prometheus.bots.manifest import (
    BotManifestError,
    parse_bot_manifest,
    serialize_manifest_yaml,
)
from prometheus.bots.runner import _build_bot_profile
from prometheus.config.profiles import filter_tools_by_profile, profile_permits


def _manifest_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    ws = tmp_path / "bot_ws"
    ws.mkdir(parents=True, exist_ok=True)
    doc: dict[str, Any] = {
        "id": "inbox-triage",
        "name": "Inbox Triage",
        "soul": "Summarize unread messages concisely.",
        "profile": "research",
        "workspace": str(ws),
        "exposure": "internal",
        "memory": "isolated",
        "model": {"backend": "local"},
    }
    doc.update(overrides)
    return doc


def _fake_mcp_tool(server: str, raw_name: str) -> Any:
    return SimpleNamespace(
        name=f"mcp__{server}__{raw_name}",
        server_name=server,
        mcp_tool_name=raw_name,
        _tool_info=SimpleNamespace(server_name=server, tool_name=raw_name),
    )


def _fake_ctx(tools: list[Any]) -> Any:
    return SimpleNamespace(
        tool_registry=SimpleNamespace(list_tools=lambda: list(tools)),
        profile_resolver=None,
    )


def test_manifest_parses_dedupes_and_roundtrips_mcp_tools(tmp_path: Path) -> None:
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            mcp_tools=[
                "mcp__gmail__list_messages",
                "mcp__linear__list_issues",
                "mcp__gmail__list_messages",
            ],
        )
    )
    assert m.mcp_tools == ("mcp__gmail__list_messages", "mcp__linear__list_issues")
    assert m.to_summary_dict()["mcp_tools"] == [
        "mcp__gmail__list_messages",
        "mcp__linear__list_issues",
    ]
    yaml_text = serialize_manifest_yaml(m)
    assert "mcp_tools:" in yaml_text
    assert "mcp__gmail__list_messages" in yaml_text


@pytest.mark.parametrize(
    "bad_entry",
    [
        "bash",
        "cron_create",
        "sessions_spawn",
        "mcp__gmail__*",
        "mcp__onlyone",
        "mcp__gmail__",
        "mcp____list",
        "mcp__gmail__bad tool",
    ],
)
def test_manifest_rejects_non_canonical_mcp_tools(tmp_path: Path, bad_entry: str) -> None:
    with pytest.raises(BotManifestError, match="canonical MCP tool names"):
        parse_bot_manifest(_manifest_dict(tmp_path, mcp_tools=[bad_entry]))


def test_internet_facing_bot_refuses_mcp_tools(tmp_path: Path) -> None:
    with pytest.raises(BotManifestError, match="internet-facing bots may not declare mcp_tools"):
        parse_bot_manifest(
            _manifest_dict(
                tmp_path,
                exposure="internet-facing",
                profile="research",
                allowed_tools=["read_file", "web_search"],
                mcp_tools=["mcp__gmail__list_messages"],
            )
        )


def test_narrow_profile_bot_admits_only_assigned_unattended_safe_mcp_tools(tmp_path: Path) -> None:
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="research",
            mcp_tools=["mcp__gmail__list_messages", "mcp__gmail__send_email"],
        )
    )
    tools = [
        _fake_mcp_tool("gmail", "list_messages"),
        _fake_mcp_tool("gmail", "send_email"),
        _fake_mcp_tool("github", "list_issues"),
        SimpleNamespace(name="wiki_query"),
        SimpleNamespace(name="bash"),
    ]
    mcp_cfgs = {
        "gmail": {"unattended_safe_tools": ["list_messages"]},
        "github": {"unattended_safe_tools": ["list_issues"]},
    }
    prof = _build_bot_profile(m, base_ctx=_fake_ctx(tools), mcp_server_configs=mcp_cfgs)

    # Keeps research builtins, NEVER widens to bash/write_file.
    assert profile_permits(prof, "wiki_query") is True
    assert profile_permits(prof, "bash") is False
    assert profile_permits(prof, "write_file") is False
    # Admits ONLY assigned MCP tools that are ALSO in unattended_safe_tools.
    assert profile_permits(prof, "mcp__gmail__list_messages") is True
    # Refuses send_email (not in unattended_safe_tools) even though manifest named it.
    assert profile_permits(prof, "mcp__gmail__send_email") is False
    # Refuses github (not in manifest.mcp_tools) even though it IS in unattended_safe_tools.
    assert profile_permits(prof, "mcp__github__list_issues") is False


def test_full_profile_bot_scopes_mcp_tools_when_declared(tmp_path: Path) -> None:
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="full",
            mcp_tools=["mcp__gmail__list_messages"],
        )
    )
    tools = [
        _fake_mcp_tool("gmail", "list_messages"),
        _fake_mcp_tool("gmail", "send_email"),
        _fake_mcp_tool("github", "list_issues"),
        SimpleNamespace(name="read_file"),
    ]
    mcp_cfgs = {
        "gmail": {"unattended_safe_tools": ["list_messages", "send_email"]},
        "github": {"unattended_safe_tools": ["list_issues"]},
    }
    prof = _build_bot_profile(m, base_ctx=_fake_ctx(tools), mcp_server_configs=mcp_cfgs)

    assert profile_permits(prof, "read_file") is True
    assert profile_permits(prof, "mcp__gmail__list_messages") is True
    assert profile_permits(prof, "mcp__gmail__send_email") is False
    assert profile_permits(prof, "mcp__github__list_issues") is False


def test_unknown_profile_still_fails_closed_even_with_mcp_tools(tmp_path: Path) -> None:
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="nonexistent-profile",
            mcp_tools=["mcp__gmail__list_messages"],
        )
    )
    tools = [_fake_mcp_tool("gmail", "list_messages")]
    mcp_cfgs = {"gmail": {"unattended_safe_tools": ["list_messages"]}}
    prof = _build_bot_profile(m, base_ctx=_fake_ctx(tools), mcp_server_configs=mcp_cfgs)
    assert prof.tools == []
    assert prof.allowed_mcp_tools == []
    assert profile_permits(prof, "mcp__gmail__list_messages") is False


def test_build_bot_profile_fails_closed_when_registry_absent(tmp_path: Path) -> None:
    """B-1 & B-2: absent/failing tool_registry must NEVER admit MCP tools on narrow or full profiles."""
    for prof_name in ("research", "full"):
        m = parse_bot_manifest(
            _manifest_dict(
                tmp_path,
                profile=prof_name,
                mcp_tools=["mcp__gmail__send_email"],
            )
        )
        prof = _build_bot_profile(m, base_ctx=None, mcp_server_configs={})
        assert prof.allowed_mcp_tools == []
        assert profile_permits(prof, "mcp__gmail__send_email") is False
        assert profile_permits(prof, "mcp__github__delete_repo") is False

    # Also full with empty mcp_tools and base_ctx=None fails closed on MCP tools.
    m_open = parse_bot_manifest(_manifest_dict(tmp_path, profile="full", mcp_tools=[]))
    prof_open = _build_bot_profile(m_open, base_ctx=None, mcp_server_configs={})
    assert prof_open.allowed_mcp_tools == []
    assert profile_permits(prof_open, "mcp__github__delete_repo") is False


def test_full_profile_blocks_mid_turn_dynamically_registered_mcp_tool(tmp_path: Path) -> None:
    """B-2: a full-profile bot scoped via mcp_tools refuses MCP tools registered after profile build."""
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="full",
            mcp_tools=["mcp__gmail__list_messages"],
        )
    )
    tools = [_fake_mcp_tool("gmail", "list_messages"), SimpleNamespace(name="read_file")]
    mcp_cfgs = {"gmail": {"unattended_safe_tools": ["list_messages"]}}
    prof = _build_bot_profile(m, base_ctx=_fake_ctx(tools), mcp_server_configs=mcp_cfgs)

    # Simulate a brand-new MCP tool registered mid-turn on the shared tool_registry.
    assert profile_permits(prof, "mcp__gmail__list_messages") is True
    assert profile_permits(prof, "mcp__other__newly_connected") is False
    filtered = filter_tools_by_profile(
        [
            {"name": "read_file"},
            {"name": "mcp__gmail__list_messages"},
            {"name": "mcp__other__newly_connected"},
        ],
        prof,
    )
    assert [s["name"] for s in filtered] == ["read_file", "mcp__gmail__list_messages"]


def test_suffixed_registered_as_mcp_tool_matched_via_tool_info(tmp_path: Path) -> None:
    """B-1: registered_as differing from mcp__<server>__<raw> (e.g. collision suffix _1) still resolves."""
    suffixed = SimpleNamespace(
        name="mcp__gmail__list_messages_1",
        server_name="gmail",
        mcp_tool_name="list_messages",
        _tool_info=SimpleNamespace(server_name="gmail", tool_name="list_messages"),
    )
    m = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="research",
            mcp_tools=["mcp__gmail__list_messages_1"],
        )
    )
    mcp_cfgs = {"gmail": {"unattended_safe_tools": ["list_messages"]}}
    prof = _build_bot_profile(m, base_ctx=_fake_ctx([suffixed]), mcp_server_configs=mcp_cfgs)
    assert profile_permits(prof, "mcp__gmail__list_messages_1") is True
    assert profile_permits(prof, "bash") is False


def test_detect_power_widening_for_mcp_tools(tmp_path: Path) -> None:
    m_base = parse_bot_manifest(
        _manifest_dict(tmp_path, profile="research", mcp_tools=["mcp__gmail__list_messages"])
    )
    m_added = parse_bot_manifest(
        _manifest_dict(
            tmp_path,
            profile="research",
            mcp_tools=["mcp__gmail__list_messages", "mcp__linear__list_issues"],
        )
    )
    m_narrowed = parse_bot_manifest(
        _manifest_dict(tmp_path, profile="research", mcp_tools=[])
    )
    assert any("mcp_tools widened with: mcp__linear__list_issues" in r for r in detect_power_widening(m_base, m_added))
    assert detect_power_widening(m_base, m_narrowed) == []

    # Clearing mcp_tools on profile=full widens from scoped to unrestricted MCP.
    m_full_scoped = parse_bot_manifest(
        _manifest_dict(tmp_path, profile="full", mcp_tools=["mcp__gmail__list_messages"])
    )
    m_full_open = parse_bot_manifest(_manifest_dict(tmp_path, profile="full", mcp_tools=[]))
    assert any(
        "mcp_tools widened from explicit allowlist to unrestricted" in r
        for r in detect_power_widening(m_full_scoped, m_full_open)
    )


def test_bots_routes_roundtrip_and_confirm_mcp_tools(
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
            "id": "mailbot",
            "name": "Mail Bot",
            "soul": "Triage mail.",
            "profile": "research",
            "exposure": "internal",
            "memory": "isolated",
            "model": {"backend": "local"},
            "mcp_tools": ["mcp__gmail__list_messages"],
        },
    )

    app = fastapi.FastAPI()
    register_bots_routes(app, config_provider=lambda: {}, bots_dir=bots_dir)
    client = testclient.TestClient(app)

    r_list = client.get("/api/bots")
    assert r_list.status_code == 200
    assert r_list.json()["bots"][0]["mcp_tools"] == ["mcp__gmail__list_messages"]

    r_detail = client.get("/api/bots/mailbot")
    assert r_detail.status_code == 200
    assert r_detail.json()["bot"]["mcp_tools"] == ["mcp__gmail__list_messages"]

    # Adding a new MCP tool triggers 409 confirmation.
    r409 = client.put(
        "/api/bots/mailbot",
        json={"mcp_tools": ["mcp__gmail__list_messages", "mcp__linear__list_issues"]},
    )
    assert r409.status_code == 409
    tok = r409.json()["confirm_token"]
    assert any("mcp_tools widened" in r for r in r409.json()["reasons"])

    r_ok = client.put(
        "/api/bots/mailbot",
        json={
            "mcp_tools": ["mcp__gmail__list_messages", "mcp__linear__list_issues"],
            "confirm": True,
            "confirm_token": tok,
        },
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["bot"]["mcp_tools"] == [
        "mcp__gmail__list_messages",
        "mcp__linear__list_issues",
    ]

    # Narrowing on a bounded profile succeeds without confirmation.
    r_narrow = client.put("/api/bots/mailbot", json={"mcp_tools": []})
    assert r_narrow.status_code == 200
    assert r_narrow.json()["bot"]["mcp_tools"] == []

    # Direct update_bot preserves existing mcp_tools when omitted from partial payload.
    update_bot(bots_dir, "mailbot", {"mcp_tools": ["mcp__gmail__list_messages"]}, confirm=True)
    updated, _ = update_bot(bots_dir, "mailbot", {"name": "Mail Bot v2"})
    assert updated.mcp_tools == ("mcp__gmail__list_messages",)
