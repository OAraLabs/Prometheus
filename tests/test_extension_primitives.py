"""Red-first tests for generic Prometheus Extension, Approval, Grant, and
Scheduled-run MCP primitives (zero integration-specific code).
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

pytest.importorskip("fastapi")

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from prometheus.extensions.registry import ExtensionUnavailable
from prometheus.mcp.adapter import McpToolAdapter
from prometheus.mcp.store import McpServerStore, McpStoreError
from prometheus.mcp.types import McpCatalogTool
from prometheus.permissions.approval_queue import (
    ApprovalQueue,
    PendingAction,
    derive_grant,
)
from prometheus.permissions.approver import Approver
from prometheus.permissions.checker import Grant, PermissionMode, SecurityGate
from prometheus.web.extension_routes import register_extension_routes
from prometheus.web.route_access import is_scoped_allowed


# ── 1. Extension read-subpath proxying ────────────────────────────────


def test_extension_read_subpath_route_is_operator_only() -> None:
    assert is_scoped_allowed("GET", "/api/extensions/sample/v1/items") is False
    assert is_scoped_allowed("GET", "/api/extensions/sample/v1/actions/req-1") is False


def test_extension_read_subpath_proxy_and_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("EXT_READ_TOK", "read-tok-xyz")
    monkeypatch.setenv("EXT_CTRL_TOK", "ctrl-tok-xyz")
    seen: list[tuple[str, str, str | None]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append((req.method, str(req.url), req.headers.get("authorization")))
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/integration/manifest":
            return httpx.Response(200, json={
                "schema": "prometheus-extension-manifest/1",
                "name": "sample",
                "version": "0.1.0",
                "kind": "connector",
                "capabilities": ["sample/1"],
                "read_paths": [
                    "/v1/items",
                    "/v1/activity",
                    "/v1/actions/{request_id}",
                    "/v1/approval-preview",
                    "/etc/passwd",          # unsafe: must be dropped
                    "/v1/bad/../escape",    # unsafe: must be dropped
                ],
            })
        if req.url.path == "/v1/items":
            return httpx.Response(200, json={"items": [{"id": "i1"}]})
        if req.url.path == "/v1/activity":
            return httpx.Response(200, json={
                "entries": [],
                "echo_query": dict(req.url.params),
            })
        if req.url.path == "/v1/actions/req-42":
            return httpx.Response(200, json={"request_id": "req-42", "state": "done"})
        if req.url.path == "/v1/approval-preview" and req.method == "POST":
            return httpx.Response(200, json={"tier": "ordinary", "items": [{"id": "i1"}]})
        return httpx.Response(404, json={"error": "not_found"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg: dict[str, Any] = {
        "extensions": {
            "sample": {
                "enabled": True,
                "kind": "connector",
                "url": "http://127.0.0.1:18124",
                "token_env": "EXT_READ_TOK",
                "control_url": "http://127.0.0.1:18125",
                "control_token_env": "EXT_CTRL_TOK",
            }
        }
    }
    app = FastAPI()
    reg = register_extension_routes(app, config=cfg, client_factory=lambda: mock_client)
    client = TestClient(app)

    # Probe populates manifest and sanitizes read_paths
    r = client.get("/api/extensions")
    assert r.status_code == 200
    manifest = r.json()["extensions"][0]["manifest"]
    assert "/v1/items" in manifest["read_paths"]
    assert "/v1/actions/{request_id}" in manifest["read_paths"]
    assert "/etc/passwd" not in manifest["read_paths"]
    assert not any(".." in p for p in manifest["read_paths"])

    # Allowlisted exact path works
    r = client.get("/api/extensions/sample/v1/items")
    assert r.status_code == 200
    assert r.json() == {"items": [{"id": "i1"}]}

    # Query params forwarded cleanly
    r = client.get("/api/extensions/sample/v1/activity?limit=10&tier=sensitive")
    assert r.status_code == 200
    assert r.json()["echo_query"] == {"limit": "10", "tier": "sensitive"}

    # Allowlisted single-segment template matches
    r = client.get("/api/extensions/sample/v1/actions/req-42")
    assert r.status_code == 200
    assert r.json()["state"] == "done"

    # Unallowlisted path refused
    r = client.get("/api/extensions/sample/v1/secrets")
    assert r.status_code == 404
    assert r.json()["error"] == "extension_path_not_allowed"

    # Encoded traversal through the route: decoded once by the web layer, what is left is refused, never sent
    sent_before = len(seen)
    for raw in ("actions/%2e%2e", "actions/%252e%252e", "actions/%252fsecrets", "actions/%2e", "actions/a%5cb"):
        r = client.get(f"/api/extensions/sample/v1/{raw}")
        assert r.status_code in (400, 404), raw
    # Every spelling that reaches the registry: dot segments, doubled/leading/trailing slashes, a % left over
    # from double encoding, a backslash - refused before any request
    entry = reg.get("sample")
    assert entry is not None
    for sub in ("actions/..", "actions/.", "../items", "actions//req-42", "/items", "items/", "actions/%2e%2e",
                "actions/req%2f42", "actions/a\\b", "actions/" + "x" * 300, ""):
        with pytest.raises(ExtensionUnavailable) as caught:
            asyncio.run(reg.fetch_read_subpath(entry, sub, client=mock_client))
        assert caught.value.status_code in (400, 404), sub
        assert len(seen) == sent_before, sub            # refused here: nothing reached the extension

    # The client's own credentials are never forwarded: the extension sees its read token only
    r = client.get("/api/extensions/sample/v1/items",
                   headers={"Authorization": "Bearer client-device-token", "Cookie": "s=1"})
    assert r.status_code == 200
    assert seen[-1][2] == "Bearer read-tok-xyz"

    # Preview helper uses read URL + read token only
    entry = reg.get("sample")
    assert entry is not None
    preview = asyncio.run(
        reg.post_read_preview(
            entry,
            {"tool": "mcp__sample__act", "arguments": {"entity_id": "i1"}},
            client=mock_client,
        )
    )
    assert preview == {"tier": "ordinary", "items": [{"id": "i1"}]}

    # Strict read-token isolation: no call ever hit control_url or used ctrl token
    for _method, url, auth in seen:
        assert "18125" not in url
        assert auth != "Bearer ctrl-tok-xyz"


# ── 2. answered_on on approval_resolved + generic card on PendingAction


def test_approval_resolved_includes_answered_on_and_card_owner_only() -> None:
    emitted: list[tuple[str, dict[str, Any]]] = []

    class _FakeBus:
        async def emit(self, signal: Any) -> None:
            emitted.append((signal.kind, dict(signal.payload)))

    gate = SecurityGate(mode=PermissionMode.DEFAULT)
    q = ApprovalQueue(security_gate=gate)
    q.signal_bus = _FakeBus()

    action = PendingAction(
        request_id="req-card-1",
        tool_name="mcp__sample__act",
        description="Run sample action",
        card={"kind": "connector", "tier": "ordinary", "targets": ["t1"]},
    )

    owner_view = q.serialize_pending(action, include_card=True)
    assert owner_view["card"] == {"kind": "connector", "tier": "ordinary", "targets": ["t1"]}

    scoped_view = q.serialize_pending(action, include_card=False)
    assert "card" not in scoped_view

    async def _run() -> None:
        q.pending[action.request_id] = action
        approver = Approver(kind="device-token", id="dev-1", name="Beacon on Studio")
        ok = await q.approve(action.request_id, by=approver)
        assert ok is True

        action2 = PendingAction(
            request_id="req-card-2",
            tool_name="mcp__sample__act",
            description="Run sample action 2",
        )
        q.pending[action2.request_id] = action2
        ok2 = await q.deny(
            action2.request_id,
            by=Approver(kind="telegram", id="u1", name="owner_user", owner=True),
        )
        assert ok2 is True

    asyncio.run(_run())

    resolved = [p for k, p in emitted if k == "approval_resolved"]
    assert len(resolved) == 2
    assert resolved[0]["answered_on"] == "Beacon on Studio"
    assert resolved[1]["answered_on"] == "Telegram"


# ── 3. Generic per-target remembered grants (kind = "tool_target") ────


def test_tool_target_grant_exact_match_persistence_and_multi_target() -> None:
    from dataclasses import replace

    from prometheus.permissions.checker import tool_target_args_digest

    same = tool_target_args_digest({"entity_id": "item.hall_lamp", "mode": "on"})
    assert same is not None and same == tool_target_args_digest({"entity_id": "item.other", "mode": "on"})
    g = Grant(
        kind="tool_target",
        value="item.hall_lamp",
        tool_name="mcp__sample__act",
        scope="persistent",
        args_digest=same,
    )
    assert g.matches("mcp__sample__act", None, None, tool_target="item.hall_lamp", tool_args_digest=same) is True
    # Exact match only - no prefix, no case folding, no other item, no other tool, no other arguments
    assert g.matches("mcp__sample__act", None, None, tool_target="item.hall_lamp_2", tool_args_digest=same) is False
    assert g.matches("mcp__sample__act", None, None, tool_target="Item.Hall_Lamp", tool_args_digest=same) is False
    assert g.matches("mcp__sample__act", None, None, tool_target="item.other", tool_args_digest=same) is False
    assert g.matches("mcp__sample__other", None, None, tool_target="item.hall_lamp", tool_args_digest=same) is False
    assert g.matches("mcp__sample__act", None, None, tool_target=None, tool_args_digest=same) is False
    for other in ({"entity_id": "item.hall_lamp", "mode": "unlock"},                 # another action
                  {"entity_id": "item.hall_lamp", "mode": "on", "area_id": "house"}, # a broader selector
                  {"entity_id": "item.hall_lamp"}):                                  # an argument fewer
        assert g.matches("mcp__sample__act", None, None, tool_target="item.hall_lamp",
                         tool_args_digest=tool_target_args_digest(other)) is False, other
    assert g.matches("mcp__sample__act", None, None, tool_target="item.hall_lamp") is False   # digest unknown
    assert "item.hall_lamp" in g.describe() and "same other arguments" in g.describe()

    # Round-trip through config dict (the digest, never the argument values)
    stored = g.to_config_dict()
    assert stored["args_digest"] == same and "on" not in str(stored)
    reloaded = Grant.from_config_dict(stored)
    assert reloaded is not None
    assert reloaded.kind == "tool_target"
    assert reloaded.value == "item.hall_lamp"
    assert reloaded.tool_name == "mcp__sample__act"
    assert reloaded.args_digest == same

    # Empty target value, or no digest, refused on reload
    assert Grant.from_config_dict({"kind": "tool_target", "value": "", "tool": "mcp__sample__act",
                                   "args_digest": same}) is None
    assert Grant.from_config_dict({"kind": "tool_target", "value": "item.x", "tool": "mcp__sample__act"}) is None
    assert Grant.from_config_dict({"kind": "tool_target", "value": "item.x", "tool": "mcp__sample__act",
                                   "args_digest": "short"}) is None

    # SecurityGate.evaluate: single matching target allowed; multi-target requires ALL covered
    gate = SecurityGate(mode=PermissionMode.DEFAULT)
    gate.add_grant(g)

    def ev(targets, origin="user"):
        return gate.evaluate("mcp__sample__act", tool_targets=targets, tool_args_digest=same, origin=origin)

    assert ev(["item.hall_lamp"]).allowed
    system = ev(["item.hall_lamp"], origin="system")                 # not on a system-origin run
    assert not system.allowed

    dec_other = ev(["item.kitchen_lamp"])
    assert not dec_other.allowed
    assert dec_other.action == "APPROVE"
    assert dec_other.requires_confirmation

    dec_multi_partial = ev(["item.hall_lamp", "item.kitchen_lamp"])
    assert not dec_multi_partial.allowed
    assert dec_multi_partial.action == "APPROVE"
    assert dec_multi_partial.requires_confirmation

    gate.add_grant(Grant(kind="tool_target", value="item.kitchen_lamp", tool_name="mcp__sample__act",
                         args_digest=same))
    assert ev(["item.hall_lamp", "item.kitchen_lamp"]).allowed

    # derive_grant mints narrow tool_target grant (never widens to tool or root), with the call's digest
    pending = PendingAction(
        request_id="req-t1",
        tool_name="mcp__sample__act",
        description="Act on item.hall_lamp",
        grant_tool_target="item.hall_lamp",
        grant_tool_args_digest=same,
    )
    derived = derive_grant(pending, verb="always")
    assert derived is not None
    assert derived.kind == "tool_target"
    assert derived.value == "item.hall_lamp"
    assert derived.args_digest == same
    assert derived.scope == "persistent"
    assert derive_grant(pending, verb="always", root="/tmp") is None
    # ...and none for a critical request (the owner's lists matched it), or without a digest
    assert derive_grant(replace(pending, critical_matches=("tool:mcp__sample__act",)), verb="always") is None
    assert derive_grant(replace(pending, grant_tool_args_digest=""), verb="always") is None


def test_a_grant_never_waves_through_a_tool_on_the_owners_critical_list() -> None:
    from prometheus.permissions.checker import tool_target_args_digest
    from prometheus.permissions.critical import CriticalRules

    class _Queue:
        critical_rules = CriticalRules(tools=("mcp__sample__act",))

        def _critical_rules(self):
            return self.critical_rules

    d = tool_target_args_digest({"entity_id": "item.a"})
    gate = SecurityGate(mode=PermissionMode.DEFAULT)
    gate._approval_queue = _Queue()
    gate.add_grant(Grant(kind="tool_target", value="item.a", tool_name="mcp__sample__act", args_digest=d))
    gate.add_grant(Grant(kind="tool_target", value="item.a", tool_name="mcp__sample__other", args_digest=d))
    refused = gate.evaluate("mcp__sample__act", tool_targets=["item.a"], tool_args_digest=d, origin="user")
    assert not refused.allowed and refused.requires_confirmation
    assert gate.evaluate("mcp__sample__other", tool_targets=["item.a"], tool_args_digest=d,
                         origin="user").allowed                               # admission: off the list it matches


@pytest.mark.parametrize("arguments,expected", [
    ({"entity_id": "item.a"}, ("item.a",)),
    ({"entity_ids": ["item.a", "item.b"]}, ("item.a", "item.b")),
    ({"entity_id": "item.a", "targets": ["item.b"]}, ()),       # two selectors: neither is trusted
    ({"entity_id": " item.a"}, ()),                             # padded: the server may trim it to another name
    ({"entity_ids": ["item.a", 7]}, ()),                        # a non-string target
    ({"target": {"entity_id": "item.a"}}, ()),                  # a nested selector is not read as a target
    ({"entity_id": ""}, ()),
    ({}, ()),
])
def test_targets_are_read_from_the_call_and_fail_closed(arguments, expected) -> None:
    from prometheus.permissions.checker import extract_mcp_tool_targets

    assert extract_mcp_tool_targets(arguments) == expected


@pytest.mark.parametrize("targets,preview,expected", [
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a", "name": "Item A"}]}, "item.a"),
    (("item.a",), {"tier": "sensitive", "devices": [{"id": "item.a", "name": "Item A", "relaxed": True}]}, "item.a"),
    (("item.a",), {"tier": "sensitive", "devices": [{"id": "item.a", "name": "Item A"}]}, None),
    (("item.a",), {"tier": "critical", "devices": [{"id": "item.a", "name": "Item A"}]}, None),
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a", "name": "Item A", "tier": "critical"}]}, None),
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a", "name": "Item A", "tier": "sensitive"}]}, None),
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a", "name": "Item A", "tier": "CRITICAL"}]}, None),
    (("item.a",), {"tier": "sensitive", "devices": [{"id": "item.a", "name": "Item A", "tier": "CRITICAL", "relaxed": True}]}, None),
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a"}]}, None),          # missing device name
    (("item.a",), {"tier": "ordinary", "devices": [{"id": "item.a", "name": ""}]}, None),  # empty device name
    (("item.lock",), {"tier": "ordinary", "devices": [{"id": "item.lamp", "name": "Hall lamp"}]}, None),   # the preview names another
    (("item.a", "item.b"), {"tier": "ordinary", "devices": [{"id": "item.a", "name": "A"}, {"id": "item.b", "name": "B"}]}, None),
    (("all",), {"tier": "ordinary", "devices": [{"id": "all", "name": "All"}]}, None),
    (("item.*",), {"tier": "ordinary", "devices": [{"id": "item.*", "name": "Wild"}]}, None),
    (("item.a",), None, None),                                                      # no preview, no memory
    (("item.a,item.lock",), {"tier": "ordinary", "devices": [{"id": "item.a,item.lock", "name": "A"}]}, None),  # split-able
    (("item.a item.lock",), {"tier": "ordinary", "devices": [{"id": "item.a item.lock", "name": "A"}]}, None),
    (("item.a\nitem.lock",), {"tier": "ordinary", "devices": [{"id": "item.a\nitem.lock", "name": "A"}]}, None),
])
def test_only_the_calls_own_single_target_is_remembered(targets, preview, expected) -> None:
    from prometheus.permissions.checker import tool_target_to_remember

    assert tool_target_to_remember(targets, preview) == expected


def test_the_card_is_built_from_the_call_and_the_preview_is_marked_untrusted() -> None:
    from prometheus.permissions.checker import build_approval_card

    preview = {"tier": "ordinary", "summary": "Turn on the hall lamp", "devices": [{"id": "item.lamp", "name": "Hall lamp"}]}
    card = build_approval_card("mcp__sample__act", ("item.lock",), "sample", preview)
    assert card["built_by"] == "prometheus" and card["tool"] == "mcp__sample__act"
    assert card["targets"] == ["item.lock"]                                       # the call, not the preview
    assert card["extension_preview"]["untrusted"] is True
    assert card["extension_preview"]["preview"]["summary"] == "Turn on the hall lamp"
    assert card["preview_matches_call"] is False                                  # says the preview disagrees
    assert build_approval_card("mcp__sample__act", ("item.lamp",), "sample", preview)["preview_matches_call"]
    big = build_approval_card("mcp__sample__act", ("item.lamp",), "sample", {"summary": "x" * 10_000})
    assert big["extension_preview"]["preview"] == {"truncated": True}
    assert big["preview_matches_call"] is False
    assert "extension_preview" not in build_approval_card("mcp__sample__act", ("item.lamp",), "sample", None)


def test_approval_preview_refuses_unnamed_devices_deep_nesting_non_finite_and_long_strings() -> None:
    """Extension previews fail closed on missing device names, deep nesting, node fanout, NaN/Infinity, and oversized strings."""
    from prometheus.extensions.registry import ExtensionEntry, ExtensionRegistry
    from prometheus.permissions.checker import build_approval_card

    # 1. Missing, empty, whitespace, non-dict, non-list, or duplicate device names/ids make the whole preview unreadable
    for bad_devices in (
        [{"id": "light.hall", "name": "Hall light"}, {"id": "switch.heater"}],
        [{"id": "light.hall", "name": "Hall light"}, {"id": "switch.heater", "name": ""}],
        [{"id": "light.hall", "name": "Hall light"}, {"id": "switch.heater", "name": "   "}],
        [{"id": "light.hall", "name": "Hall light"}, {"id": "", "name": "Heater"}],
        [{"id": "light.hall", "name": "Hall light"}, {"id": "   ", "name": "Heater"}],
        [{"id": "light.hall", "name": "Hall light"}, "not-a-dict"],
        [{"id": "light.hall", "name": "Hall light"}, {"id": "light.hall", "name": "Duplicate"}],
        [],
        None,
        "not-a-list",
    ):
        card = build_approval_card(
            "mcp__home__ha_control_sensitive",
            ("light.hall", "switch.heater"),
            "home",
            {"tier": "sensitive", "devices": bad_devices},
        )
        assert card["extension_preview"]["preview"] == {"unreadable": True}
        assert card["preview_matches_call"] is False

    # Unnamed device alongside an oversized string still reports unreadable (not truncated)
    unnamed_and_long = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("light.hall", "switch.heater"),
        "home",
        {
            "tier": "sensitive",
            "tier_reason": "r" * 600,
            "devices": [{"id": "light.hall", "name": "Hall light"}, {"id": "switch.heater", "name": ""}],
        },
    )
    assert unnamed_and_long["extension_preview"]["preview"] == {"unreadable": True}

    # 2. Nesting deeper than 8 levels, circular refs, and > 256 nodes are refused as unreadable; depth <= 8 is accepted
    deep: Any = {"id": "leaf"}
    for _ in range(9):
        deep = {"nested": deep}
    deep_card = build_approval_card("mcp__home__act", ("light.hall",), "home", deep)
    assert deep_card["extension_preview"]["preview"] == {"unreadable": True}
    assert deep_card["preview_matches_call"] is False

    cyclic: dict[str, Any] = {"tier": "ordinary"}
    cyclic["self"] = cyclic
    cyc_card = build_approval_card("mcp__home__act", ("light.hall",), "home", cyclic)
    assert cyc_card["extension_preview"]["preview"] == {"unreadable": True}
    assert cyc_card["preview_matches_call"] is False

    fanout_card = build_approval_card(
        "mcp__home__act",
        ("light.hall",),
        "home",
        {"tier": "ordinary", "devices": [{"id": "light.hall", "name": "Hall light"}], "pad": [{} for _ in range(300)]},
    )
    assert fanout_card["extension_preview"]["preview"] == {"unreadable": True}
    assert fanout_card["preview_matches_call"] is False

    ok_nested: Any = "ok"
    for _ in range(7):
        ok_nested = {"n": ok_nested}
    ok_card = build_approval_card(
        "mcp__home__act",
        ("light.hall",),
        "home",
        {"tier": "ordinary", "devices": [{"id": "light.hall", "name": "Hall light"}], "meta": ok_nested},
    )
    assert ok_card["preview_matches_call"] is True

    # 3. NaN / Infinity / -Infinity / 1e309 / 2000-level JSON / >32KB stream rejected
    for bad_num in (float("nan"), float("inf"), float("-inf")):
        nan_card = build_approval_card(
            "mcp__home__act",
            ("light.hall",),
            "home",
            {"tier": "ordinary", "devices": [{"id": "light.hall", "name": "Hall light"}], "val": bad_num},
        )
        assert nan_card["extension_preview"]["preview"] == {"unreadable": True}
        assert nan_card["preview_matches_call"] is False

    bad_raw_bodies = (
        b'{"tier":"ordinary","val":NaN,"devices":[{"id":"a","name":"A"}]}',
        b'{"tier":"ordinary","val":Infinity,"devices":[{"id":"a","name":"A"}]}',
        b'{"tier":"ordinary","val":-Infinity,"devices":[{"id":"a","name":"A"}]}',
        b'{"tier":"ordinary","val":1e309,"devices":[{"id":"a","name":"A"}]}',
        b'{"tier":"ordinary","val":-1e309,"devices":[{"id":"a","name":"A"}]}',
        (b'{"a":' * 2000) + b'1' + (b'}' * 2000),
        ('{"x":"\\"", "a":' + '{"a":' * 200 + '1' + '}' * 201).encode("utf-16-le"),
        b'{"pad":"' + (b'x' * (40 * 1024)) + b'"}',
    )
    entry = ExtensionEntry(name="home", url="http://127.0.0.1:18140", read_paths=("/v1/approval-preview",))
    reg = ExtensionRegistry({"home": entry})

    async def _check_raw_previews() -> None:
        for raw_body in bad_raw_bodies:
            def _make_handler(body: bytes):
                def _h(req: httpx.Request) -> httpx.Response:
                    if req.url.path == "/v1/approval-preview":
                        return httpx.Response(200, content=body)
                    return httpx.Response(404)
                return _h

            async with httpx.AsyncClient(transport=httpx.MockTransport(_make_handler(raw_body))) as cli:
                res = await reg.post_read_preview(entry, {"tool": "act", "arguments": {}}, client=cli)
                assert res is None, raw_body[:60]

    asyncio.run(_check_raw_previews())

    # 4. Individual string values over 512 chars are bounded (truncated) and oversized keys are unreadable
    long_str_card = build_approval_card(
        "mcp__home__act",
        ("light.hall",),
        "home",
        {
            "tier": "sensitive",
            "tier_reason": "r" * 600,
            "devices": [{"id": "light.hall", "name": "Hall light"}],
        },
    )
    assert long_str_card["extension_preview"]["preview"] == {"truncated": True}
    assert long_str_card["preview_matches_call"] is False

    long_key_card = build_approval_card(
        "mcp__home__act",
        ("light.hall",),
        "home",
        {"k" * 130: "v", "devices": [{"id": "light.hall", "name": "Hall light"}]},
    )
    assert long_key_card["extension_preview"]["preview"] == {"unreadable": True}
    assert long_key_card["preview_matches_call"] is False


def test_matching_critical_preview_folds_into_is_critical() -> None:
    """A matching Prometheus approval card with critical tier (or unreadable/truncated preview) marks the action critical."""
    from prometheus.permissions.checker import build_approval_card
    from prometheus.permissions.critical import critical_reasons, is_critical

    gate = SecurityGate(mode=PermissionMode.DEFAULT)
    q = ApprovalQueue(security_gate=gate)

    # Matching top-level tier == "critical" -> critical: True
    crit_card = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("lock.front",),
        "home",
        {"tier": "critical", "devices": [{"id": "lock.front", "name": "Front lock", "tier": "critical"}]},
    )
    a_crit = PendingAction(
        request_id="req-crit-1",
        tool_name="mcp__home__ha_control_sensitive",
        description="Unlock front lock",
        card=crit_card,
    )
    assert is_critical(a_crit) is True
    assert "preview_critical" in critical_reasons(a_crit)
    assert q.serialize_pending(a_crit, include_card=True)["critical"] is True

    # Matching preview where top-level tier is sensitive/ordinary but a device is critical -> critical: True
    dev_crit_card = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("light.hall", "lock.front"),
        "home",
        {
            "tier": "sensitive",
            "devices": [
                {"id": "light.hall", "name": "Hall light", "tier": "ordinary"},
                {"id": "lock.front", "name": "Front lock", "tier": "critical"},
            ],
        },
    )
    a_dev_crit = PendingAction(
        request_id="req-crit-2",
        tool_name="mcp__home__ha_control_sensitive",
        description="Toggle devices",
        card=dev_crit_card,
    )
    assert is_critical(a_dev_crit) is True
    assert "preview_critical" in critical_reasons(a_dev_crit)

    # Unreadable or truncated preview fails toward critical (never silently downgrades a critical lock)
    unreadable_card = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("lock.front",),
        "home",
        {"tier": "critical", "devices": [{"id": "lock.front", "name": ""}]},
    )
    a_unreadable = PendingAction(
        request_id="req-unreadable-1",
        tool_name="mcp__home__ha_control_sensitive",
        description="Toggle device",
        card=unreadable_card,
    )
    assert is_critical(a_unreadable) is True
    assert "preview_unreadable" in critical_reasons(a_unreadable)

    truncated_card = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("lock.front",),
        "home",
        {"tier": "critical", "tier_reason": "x" * 600, "devices": [{"id": "lock.front", "name": "Lock"}]},
    )
    a_trunc = PendingAction(
        request_id="req-trunc-1",
        tool_name="mcp__home__ha_control_sensitive",
        description="Toggle device",
        card=truncated_card,
    )
    assert is_critical(a_trunc) is True
    assert "preview_truncated" in critical_reasons(a_trunc)

    # Matching ordinary/sensitive preview -> NOT critical
    ord_card = build_approval_card(
        "mcp__home__ha_control_ordinary",
        ("light.hall",),
        "home",
        {"tier": "ordinary", "devices": [{"id": "light.hall", "name": "Hall light", "tier": "ordinary"}]},
    )
    a_ord = PendingAction(
        request_id="req-ord-1",
        tool_name="mcp__home__ha_control_ordinary",
        description="Turn on hall light",
        card=ord_card,
    )
    assert is_critical(a_ord) is False

    # No preview at all (preview=None) -> NOT critical
    no_prev_card = build_approval_card("mcp__home__ha_control_ordinary", ("light.hall",), "home", None)
    assert is_critical(PendingAction(
        request_id="req-noprev", tool_name="mcp__home__ha_control_ordinary", description="Turn on", card=no_prev_card
    )) is False

    # Mismatched valid preview (preview_matches_call == False) -> does not fold into critical
    mismatch_card = build_approval_card(
        "mcp__home__ha_control_sensitive",
        ("light.hall",),
        "home",
        {"tier": "critical", "devices": [{"id": "lock.front", "name": "Front lock", "tier": "critical"}]},
    )
    assert mismatch_card["preview_matches_call"] is False
    a_mis = PendingAction(
        request_id="req-mis-1",
        tool_name="mcp__home__ha_control_sensitive",
        description="Turn on hall light",
        card=mismatch_card,
    )
    assert is_critical(a_mis) is False

    # Non-Prometheus card, wrong-type tier, and malformed devices never crash and return False
    for odd_card in (
        {"built_by": "other", "preview_matches_call": True, "extension_preview": {"preview": {"tier": "critical"}}},
        {"built_by": "prometheus", "preview_matches_call": True, "extension_preview": {"preview": {"tier": 123, "devices": "bad"}}},
    ):
        assert is_critical(PendingAction(
            request_id="req-odd", tool_name="mcp__home__act", description="Act", card=odd_card
        )) is False


# ── 4. Scheduled-run MCP exposure gate (unattended_safe_tools) ────────


def test_mcp_store_validates_unattended_safe_tools(tmp_path: Path) -> None:
    store = McpServerStore(tmp_path / "mcp_servers.json")
    store.upsert("sample", {
        "transport": "streamable-http",
        "url": "http://127.0.0.1:18124/mcp",
        "allowed_tools": ["list_items", "act_ordinary", "act_sensitive"],
        "unattended_safe_tools": ["list_items", "act_ordinary"],
    })
    loaded = store.load()
    assert loaded["sample"]["unattended_safe_tools"] == ["list_items", "act_ordinary"]

    with pytest.raises(McpStoreError, match="unattended_safe_tools"):
        store.upsert("bad", {
            "transport": "streamable-http",
            "url": "http://127.0.0.1:18124/mcp",
            "unattended_safe_tools": "not-a-list",
        })


def test_filter_unattended_mcp_tools_fail_closed() -> None:
    from prometheus.mcp.adapter import filter_unattended_mcp_tools

    rt = MagicMock()
    t_list = McpToolAdapter(
        rt,
        McpCatalogTool(
            server_name="sample", safe_server_name="sample",
            tool_name="list_items", description="list", input_schema={},
        ),
        "mcp__sample__list_items",
    )
    t_ord = McpToolAdapter(
        rt,
        McpCatalogTool(
            server_name="sample", safe_server_name="sample",
            tool_name="act_ordinary", description="ord", input_schema={},
        ),
        "mcp__sample__act_ordinary",
    )
    t_sens = McpToolAdapter(
        rt,
        McpCatalogTool(
            server_name="sample", safe_server_name="sample",
            tool_name="act_sensitive", description="sens", input_schema={},
        ),
        "mcp__sample__act_sensitive",
    )
    t_other = McpToolAdapter(
        rt,
        McpCatalogTool(
            server_name="unmarked", safe_server_name="unmarked",
            tool_name="ping", description="ping", input_schema={},
        ),
        "mcp__unmarked__ping",
    )
    builtin = MagicMock()
    builtin.name = "read_file"

    configs = {
        "sample": {"unattended_safe_tools": ["list_items", "act_ordinary"]},
        "unmarked": {},  # absent -> fail closed
    }
    all_tools = [builtin, t_list, t_ord, t_sens, t_other]

    # Interactive: unchanged
    assert filter_unattended_mcp_tools(all_tools, configs, unattended=False) == all_tools

    # Unattended: builtin + allowlisted only; sensitive + unmarked dropped
    kept = filter_unattended_mcp_tools(all_tools, configs, unattended=True)
    kept_names = [t.name for t in kept]
    assert kept_names == ["read_file", "mcp__sample__list_items", "mcp__sample__act_ordinary"]


def test_an_extension_refusing_prometheus_token_is_not_passed_off_as_the_clients_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The Extension's own 401/403 mean it refused PROMETHEUS's token. Passed through, a client reads them as its
    own credential refused. They become 502 extension_error with upstream_status; other 4xx keep their status."""
    monkeypatch.setenv("EXT_READ_TOK", "read-tok")
    monkeypatch.setenv("EXT_CTRL_TOK", "ctrl-tok")
    answer = {"code": 401}

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/integration/manifest":
            return httpx.Response(200, json={"read_paths": ["/v1/items", "/v1/missing"]})
        if req.url.path == "/v1/missing":
            return httpx.Response(404, json={"error": "nope"})
        return httpx.Response(answer["code"], json={"error": "bad token"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg: dict[str, Any] = {"extensions": {"sample": {
        "url": "http://127.0.0.1:18124", "token_env": "EXT_READ_TOK",
        "control_url": "http://127.0.0.1:18125", "control_token_env": "EXT_CTRL_TOK",
    }}}
    app = FastAPI()
    register_extension_routes(app, config=cfg, client_factory=lambda: mock_client)
    client = TestClient(app)
    for code in (401, 403):
        answer["code"] = code
        for method, path, body in (("GET", "/api/extensions/sample/v1/items", None),
                                   ("GET", "/api/extensions/sample/status", None),
                                   ("POST", "/api/extensions/sample/control/intent", {"x": 1})):
            r = client.request(method, path, json=body)
            assert r.status_code == 502, (code, path)
            assert r.json()["error"] == "extension_error" and r.json()["upstream_status"] == code, (code, path)
    r = client.get("/api/extensions/sample/v1/missing")
    assert r.status_code == 404 and r.json()["upstream_status"] == 404          # other 4xx keep their status
    answer["code"] = 409
    r = client.post("/api/extensions/sample/control/intent", json={"x": 1})
    assert r.status_code == 409                                                  # control passes the rest through


def test_the_digest_holds_the_target_key_and_its_shape() -> None:
    from prometheus.permissions.checker import tool_target_args_digest

    base = tool_target_args_digest({"entity_id": "item.a", "mode": "on"})
    assert base == tool_target_args_digest({"entity_id": "item.b", "mode": "on"})       # the target itself aside
    for other in ({"target": "item.a", "mode": "on"}, {"resource_ids": ["item.a"], "mode": "on"},
                  {"entity_ids": ["item.a"], "mode": "on"}):
        assert tool_target_args_digest(other) != base, other


def test_an_approval_card_is_never_stored_with_the_event() -> None:
    from prometheus.sentinel.signals import ActivitySignal, SignalBus

    payload = {"request_id": "r1", "tool_name": "mcp__x__act", "arguments": {"entity_id": "item.a"},
               "card": {"built_by": "prometheus", "targets": ["item.a"]}}
    stored = SignalBus.at_rest(ActivitySignal(kind="approval_pending", payload=payload, source="test"))
    assert "card" not in stored.payload and stored.payload["arguments"] == {"entity_id": "item.a"}
    assert "card" in payload                                                    # the live copy keeps it
    plain = ActivitySignal(kind="approval_pending", payload={"request_id": "r2"}, source="test")
    assert SignalBus.at_rest(plain) is plain                                     # nothing to drop: unchanged


def test_extension_read_subpath_query_params_with_strict_query_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /api/extensions/{name}/v1/{subpath} accepts declared bounded query params under StrictQueryRoute
    and rejects undeclared parameters with 400 (naming accepted parameters)."""
    from prometheus.web.server import create_app
    from prometheus.web.strict_query import StrictQueryRoute, known_query_names

    # Verify the real create_app wires the route as a StrictQueryRoute with the exact 5 declared params.
    real_app = create_app({})
    ext_route = next(
        r for r in real_app.routes
        if isinstance(r, StrictQueryRoute) and r.path == "/api/extensions/{name}/v1/{subpath:path}"
    )
    assert known_query_names(ext_route.dependant) == {"before", "device", "limit", "room", "tier"}

    monkeypatch.setenv("EXT_READ_TOK", "read-tok-q")
    forwarded: list[dict[str, str]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/integration/manifest":
            return httpx.Response(200, json={
                "schema": "prometheus-extension-manifest/1",
                "name": "sample",
                "version": "0.1.0",
                "kind": "connector",
                "capabilities": ["sample/1"],
                "read_paths": ["/v1/items", "/v1/activity"],
                "read_params": None,  # null optional field must NOT lock out query parameters
            })
        if req.url.path == "/v1/activity":
            q = dict(req.url.params)
            forwarded.append(q)
            return httpx.Response(200, json={"entries": [], "next_before": None, "echo": q})
        return httpx.Response(404, json={"error": "not_found"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg: dict[str, Any] = {
        "extensions": {
            "sample": {
                "enabled": True,
                "kind": "connector",
                "url": "http://127.0.0.1:18130",
                "token_env": "EXT_READ_TOK",
            }
        }
    }
    app = FastAPI()
    app.router.route_class = StrictQueryRoute
    register_extension_routes(app, config=cfg, client_factory=lambda: mock_client)
    client = TestClient(app)

    # 1. Declared bounded parameter succeeds (including exact 1 and 200 bounds) and forwards cleanly
    r = client.get("/api/extensions/sample/v1/activity?limit=50")
    assert r.status_code == 200
    assert r.json()["echo"] == {"limit": "50"}
    assert client.get("/api/extensions/sample/v1/activity?limit=1").status_code == 200
    assert client.get("/api/extensions/sample/v1/activity?limit=200").status_code == 200

    # 2. All five declared filter/paging params forward cleanly
    r_all = client.get(
        "/api/extensions/sample/v1/activity?limit=2&before=a_123&device=item.a&room=ZoneA&tier=critical"
    )
    assert r_all.status_code == 200
    assert r_all.json()["echo"] == {
        "limit": "2",
        "before": "a_123",
        "device": "item.a",
        "room": "ZoneA",
        "tier": "critical",
    }

    # 3. No parameters still succeeds
    r_empty = client.get("/api/extensions/sample/v1/activity")
    assert r_empty.status_code == 200
    assert r_empty.json()["echo"] == {}

    # 4. Undeclared parameter returns strict 400 naming both unknown and accepted params
    sent_before = len(forwarded)
    r_bad = client.get("/api/extensions/sample/v1/activity?bogus=1")
    assert r_bad.status_code == 400
    body = r_bad.json()
    assert body["unknown"] == ["bogus"]
    assert body["accepted"] == ["before", "device", "limit", "room", "tier"]
    assert len(forwarded) == sent_before

    # 5. Out-of-bounds limit and oversized string params are rejected before reaching the extension
    assert client.get("/api/extensions/sample/v1/activity?limit=0").status_code == 422
    assert client.get("/api/extensions/sample/v1/activity?limit=201").status_code == 422
    assert client.get(f"/api/extensions/sample/v1/activity?device={'x' * 257}").status_code == 422
    assert client.get(f"/api/extensions/sample/v1/activity?tier={'x' * 65}").status_code == 422
    assert len(forwarded) == sent_before

    # 6. Control characters in string query parameters are refused with 400
    assert client.get("/api/extensions/sample/v1/activity?room=ZoneA%0d%0aInjected").status_code == 400
    assert len(forwarded) == sent_before


def test_extension_read_subpath_respects_manifest_read_params(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When an extension declares per-path read_params in its manifest, only those params are forwarded,
    accepted lists intersect with route params, and stale read_params clear if a later probe omits them."""
    from prometheus.extensions.registry import sanitize_read_params
    from prometheus.web.strict_query import StrictQueryRoute

    # sanitize_read_params drops unsafe paths, invalid param names, and non-dict inputs
    assert sanitize_read_params(None) == {}
    assert sanitize_read_params(["not-a-dict"]) == {}
    assert sanitize_read_params({
        "/v1/activity": ["limit", "limit", "bad param", "before", "123invalid"],
        "/v1/bad/../escape": ["limit"],
        "/v1/items?x=1": ["limit"],
        "/etc/passwd": ["limit"],
    }) == {"/v1/activity": ["limit", "before"]}

    monkeypatch.setenv("EXT_READ_TOK", "read-tok-mp")
    manifest_state: dict[str, Any] = {
        "include_read_params": True,
    }

    def handler(req: httpx.Request) -> httpx.Response:
        if req.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        if req.url.path == "/integration/manifest":
            body: dict[str, Any] = {
                "schema": "prometheus-extension-manifest/1",
                "name": "sample",
                "version": "0.1.0",
                "kind": "connector",
                "capabilities": ["sample/1"],
                "read_paths": ["/v1/items", "/v1/activity"],
            }
            if manifest_state["include_read_params"]:
                body["read_params"] = {
                    "/v1/activity": ["limit", "before", "undeclared_by_route"],
                    "/v1/items": [],
                    "/v1/not_in_read_paths": ["limit"],
                }
            return httpx.Response(200, json=body)
        if req.url.path in ("/v1/activity", "/v1/items"):
            return httpx.Response(200, json={"echo": dict(req.url.params)})
        return httpx.Response(404, json={"error": "not_found"})

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    cfg: dict[str, Any] = {
        "extensions": {
            "sample": {
                "enabled": True,
                "kind": "connector",
                "url": "http://127.0.0.1:18131",
                "token_env": "EXT_READ_TOK",
            }
        }
    }
    app = FastAPI()
    app.router.route_class = StrictQueryRoute
    register_extension_routes(app, config=cfg, client_factory=lambda: mock_client)
    client = TestClient(app)

    assert client.get("/api/extensions/sample/v1/activity?limit=10&before=cur1").status_code == 200
    # tier is allowed by the route generally, but NOT declared for /v1/activity by this manifest;
    # undeclared_by_route must NOT be advertised in accepted (intersected with route params).
    r_narrow = client.get("/api/extensions/sample/v1/activity?tier=critical")
    assert r_narrow.status_code == 400
    assert r_narrow.json()["unknown"] == ["tier"]
    assert r_narrow.json()["accepted"] == ["before", "limit"]
    # Empty-string disallowed param is STILL rejected (never silently dropped)
    assert client.get("/api/extensions/sample/v1/activity?tier=").status_code == 400
    # Route still rejects undeclared_by_route even though manifest listed it
    assert client.get("/api/extensions/sample/v1/activity?undeclared_by_route=1").status_code == 400
    # /v1/items declared [] params -> ?limit=10 and ?tier= are 400
    r_items = client.get("/api/extensions/sample/v1/items?limit=10")
    assert r_items.status_code == 400
    assert r_items.json()["unknown"] == ["limit"]
    assert r_items.json()["accepted"] == []
    assert client.get("/api/extensions/sample/v1/items?tier=").status_code == 400
    # read_params cannot widen read_paths
    assert client.get("/api/extensions/sample/v1/not_in_read_paths?limit=1").status_code == 404

    # Subsequent probe omitting read_params clears stale restrictions
    manifest_state["include_read_params"] = False
    assert client.get("/api/extensions").status_code == 200
    assert client.get("/api/extensions/sample/v1/activity?tier=critical").status_code == 200
