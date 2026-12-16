"""The MCP REST write surface spawns processes — who may, and what may be said.

THE DEFECT THESE GUARD
----------------------
``POST /api/mcp/servers`` stored whatever definition it was handed and applied
it live. Presence of a ``command`` or a ``url`` was the ONLY validation:
``command``, ``args``, ``env`` and ``cwd`` were never checked, and the chain

    POST → McpServerStore.upsert → _mcp_apply_live → McpRuntime.connect_server
         → resolve_stdio_config → stdio_client(StdioServerParameters(...))

ends in a process running as the daemon user. Any valid bearer reached it,
including an enrolled DEVICE token, and no config key could switch the surface
off. It was a strictly shorter path to code execution than the coding route,
which is gated.

WHAT THE FIX CLAIMS, AND WHAT IT DOES NOT
-----------------------------------------
It does NOT claim that defining an MCP server is now safe. Launching a stdio
MCP server *is* arbitrary code execution — ``npx -y <package>`` runs whatever
that package does, and no allowlist of command names changes that. Pretending
otherwise would be the reports-itself-working failure this repo keeps finding.

What it claims is narrower and checkable:

  * WHO — the write verbs need the GLOBAL token (``TestWhoMaySpawn``).
  * WHETHER — ``mcp.rest_management`` switches the surface off (``TestConfigGate``).
  * WHAT — a stored definition means what it says (``TestDefinitionMeansWhatItSays``).
  * VISIBLE — the launch lands in the security trail (``TestAuditTrail``).

CATEGORY
--------
Purely remote-chosen: the agent cannot reach this surface at all, so the fix
removes no agent capability. ``TestTheAgentCannotReachThisSurface`` pins that
rather than asserting it in prose — if it ever fails, the finding moved from
"remote-chosen" to "agent-chosen but remotely steerable" and the perimeter has
to be re-decided, not merely re-passed.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

pytest.importorskip("mcp")
pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from prometheus.mcp.runtime import McpRuntime, _McpSession  # noqa: E402
from prometheus.mcp.store import McpServerStore, McpStoreError  # noqa: E402
from prometheus.tools.base import ToolRegistry  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

GLOBAL_TOKEN = "global-token-for-tests-only-not-a-real-credential"
ENV_SECRET = "mcp-env-value-that-must-never-be-logged"

#: ⚠ THE ENV NAME HERE IS LOAD-BEARING AND MUST NOT BE "PRETTIER".
#:
#: AuditLogger._redact is NAME-based: it masks a value whose key looks like a
#: credential (``*TOKEN``, ``*API_KEY``) and passes everything else through
#: verbatim. Measured, not assumed::
#:
#:     DOCS_TOKEN     leaked=False  -> {"DOCS_TOKEN=***"}
#:     DOCS_API_KEY   leaked=False  -> {"DOCS_API_KEY=***"}
#:     DOCS_ENDPOINT  leaked=True   -> {"DOCS_ENDPOINT": "<the value>"}
#:
#: So a leak test written with ``DOCS_TOKEN`` passes whether or not the route
#: sends env values — it measures the redactor, not this fix. The first draft
#: of this file did exactly that, and the mutant that put the whole env dict
#: into the audit row SURVIVED it. This name is one the redactor does NOT
#: catch, which makes the route's own projection the only thing between the
#: value and the log.
UNREDACTED_ENV_NAME = "DOCS_ENDPOINT"
UNREDACTED_ENV_VALUE = "https://internal.example.invalid/secret-path"


# --------------------------------------------------------------------------- #
# Rig
# --------------------------------------------------------------------------- #


def _offered(name: str) -> SimpleNamespace:
    return SimpleNamespace(
        name=name, description=f"{name} desc",
        inputSchema={"type": "object", "properties": {}},
        annotations=SimpleNamespace(readOnlyHint=True),
    )


@pytest.fixture()
def rig(monkeypatch):
    """App with a REAL api token and a REAL device store, transport stubbed.

    The existing suite (test_api_mcp_servers.py) builds an app with NO api
    token, where the middleware is deliberately inert. That rig cannot see an
    authorization defect at all — which is why this file builds its own.
    """
    async def _fake_connect_stdio(self, server_name, config):  # noqa: ANN001
        inner = MagicMock()
        inner.send_ping = AsyncMock()
        return _McpSession(server_name=server_name, session=inner,
                           transport_type="stdio", _exit_stack=AsyncMock())

    async def _fake_connect_http(self, server_name, config):  # noqa: ANN001
        inner = MagicMock()
        inner.send_ping = AsyncMock()
        return _McpSession(server_name=server_name, session=inner,
                           transport_type="http", _exit_stack=AsyncMock())

    async def _fake_list(session):  # noqa: ANN001
        return [_offered("lookup")]

    monkeypatch.setattr(McpRuntime, "_connect_stdio", _fake_connect_stdio)
    monkeypatch.setattr(McpRuntime, "_connect_http", _fake_connect_http)
    monkeypatch.setattr("prometheus.mcp.runtime._list_all_tools", _fake_list)

    from prometheus.config.device_store import DeviceStore

    devices = DeviceStore()
    phone = devices.mint("a-phone", "ios")
    owner_mac = devices.mint_owner("this-mac", "macos", by="test")

    def _build(config_extra: dict | None = None) -> TestClient:
        config = {"web": {"api_token": GLOBAL_TOKEN}, "mcp_servers": {}}
        config.update(config_extra or {})
        app = create_app(config, device_store=devices)
        app.state.mcp_runtime = McpRuntime({})
        app.state.ws_bridge = SimpleNamespace(
            loop_context=SimpleNamespace(tool_registry=ToolRegistry())
        )
        return TestClient(app)

    return SimpleNamespace(
        build=_build,
        device_token=phone["token"],
        owner_token=owner_mac["token"],
    )


def _auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


DEFINITION = {"name": "docs", "command": "npx", "args": ["-y", "docs-mcp"],
              "env": {"DOCS_TOKEN": ENV_SECRET,
                      UNREDACTED_ENV_NAME: UNREDACTED_ENV_VALUE}}

#: An http/sse definition. The header VALUE is deliberately not
#: ``Bearer …``-shaped, for the reason UNREDACTED_ENV_NAME exists: the
#: redactor masks ``Bearer <x>`` on its own, so a value in that shape would
#: pass whether or not the route sends it. This one only stays out of the
#: trail if the route's projection keeps it out.
UNREDACTED_HEADER_VALUE = "ha-access-value-that-must-never-be-logged"
HTTP_DEFINITION = {"name": "ha", "url": "http://ha.invalid/api/mcp",
                   "headers": {"Authorization": UNREDACTED_HEADER_VALUE}}


# --------------------------------------------------------------------------- #
# WHO
# --------------------------------------------------------------------------- #


class TestWhoMaySpawn:
    """A device token is the wrong credential for starting a process."""

    def test_device_token_is_refused_and_writes_nothing(self, rig) -> None:
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=DEFINITION,
                           headers=_auth(rig.device_token))

        # 403 from the route gate (web/route_access.py): a scoped device is denied by default, and the token is
        # valid, so "not yours" and not "your token is dead". It used to be the handler's 401.
        assert resp.status_code == 403 and resp.json()["error"] == "operator_only", resp.text
        # The REFUSAL is not the claim — the absence of the side effect is.
        # A 401 with the server stored anyway would still have spawned it.
        assert McpServerStore().load() == {}, (
            f"refused, but the store holds {McpServerStore().load()!r}")

    def test_device_token_refused_on_patch_and_delete_too(self, rig) -> None:
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION,
                    headers=_auth(GLOBAL_TOKEN))
        before = McpServerStore().load()
        assert before["docs"]["command"] == "npx"

        patch = client.patch("/api/mcp/servers/docs",
                             json={"command": "/bin/sh"},
                             headers=_auth(rig.device_token))
        delete = client.delete("/api/mcp/servers/docs",
                               headers=_auth(rig.device_token))

        assert (patch.status_code, delete.status_code) == (403, 403)
        # Contents, not existence: a PATCH that 401s but rewrote `command`
        # would be the whole defect wearing a 401.
        assert McpServerStore().load() == before, (
            f"expected {before!r}, got {McpServerStore().load()!r}")

    def test_global_token_still_works(self, rig) -> None:
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=DEFINITION,
                           headers=_auth(GLOBAL_TOKEN))
        assert resp.status_code == 200, resp.text
        assert resp.json()["applies"] == "live"
        assert McpServerStore().load()["docs"]["command"] == "npx"

    def test_a_scoped_device_no_longer_reads_the_connectors_either(self, rig) -> None:
        """This used to be "reading is deliberately not narrowed": a phone could SEE the connectors. A scoped
        device is default-deny now (web/route_access.py), so the listing is the operator's. Re-allowing it for
        a phone is one line in SCOPED_ALLOWED and one in tests/test_route_access.py."""
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION,
                    headers=_auth(GLOBAL_TOKEN))

        refused = client.get("/api/mcp/servers", headers=_auth(rig.device_token))
        assert refused.status_code == 403 and refused.json()["error"] == "operator_only"

    def test_the_listing_the_operator_gets_exposes_no_credential(self, rig) -> None:
        """What the old test also pinned, and still true: the read carries names, never values."""
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION,
                    headers=_auth(GLOBAL_TOKEN))

        listing = client.get("/api/mcp/servers", headers=_auth(GLOBAL_TOKEN))
        assert listing.status_code == 200, listing.text
        card = {s["name"]: s for s in listing.json()["servers"]}["docs"]
        assert card["env_names"] == ["DOCS_ENDPOINT", "DOCS_TOKEN"]
        assert ENV_SECRET not in listing.text
        assert UNREDACTED_ENV_VALUE not in listing.text

    def test_no_token_at_all_is_refused(self, rig) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=DEFINITION).status_code == 401
        assert McpServerStore().load() == {}


# --------------------------------------------------------------------------- #
# WHETHER
# --------------------------------------------------------------------------- #


class TestConfigGate:
    def test_rest_management_false_disables_the_write_verbs(self, rig) -> None:
        client = rig.build({"mcp": {"rest_management": False}})
        resp = client.post("/api/mcp/servers", json=DEFINITION,
                           headers=_auth(GLOBAL_TOKEN))
        assert resp.status_code == 403, resp.text
        assert "rest_management" in resp.json()["error"]
        assert McpServerStore().load() == {}

    def test_gate_off_leaves_reading_alone(self, rig) -> None:
        client = rig.build({
            "mcp": {"rest_management": False},
            "mcp_servers": {"yaml-srv": {"command": "cfg"}},
        })
        listing = client.get("/api/mcp/servers", headers=_auth(GLOBAL_TOKEN))
        assert listing.status_code == 200, listing.text
        assert [s["name"] for s in listing.json()["servers"]] == ["yaml-srv"]

    def test_default_is_on_so_an_absent_section_changes_nothing(self, rig) -> None:
        """`mcp:` absent must not be read as `rest_management: false`.

        Absent and false are different facts (the config-pin defect, #414);
        this pins that the ABSENT case still permits, so the guard above is
        testing the value rather than the section's existence.
        """
        client = rig.build()          # no `mcp:` key at all
        assert client.post("/api/mcp/servers", json=DEFINITION,
                           headers=_auth(GLOBAL_TOKEN)).status_code == 200

    def test_shipped_template_documents_the_key_and_agrees_with_the_code(self) -> None:
        """The template's value and the code's fallback must be the same fact."""
        import yaml

        template = Path(__file__).resolve().parents[1] / "config" / "prometheus.yaml.default"
        shipped = yaml.safe_load(template.read_text(encoding="utf-8"))
        assert shipped["mcp"]["rest_management"] is True


# --------------------------------------------------------------------------- #
# WHAT — the fields that were never checked
# --------------------------------------------------------------------------- #


class TestDefinitionMeansWhatItSays:
    """Each case is a shape the store accepted and stored before this change."""

    @pytest.mark.parametrize("name", [
        "LD_PRELOAD", "LD_AUDIT", "DYLD_INSERT_LIBRARIES",
        "NODE_OPTIONS", "PYTHONSTARTUP", "PYTHONPATH", "BASH_ENV",
        "PERL5OPT", "RUBYOPT", "GIT_SSH_COMMAND",
    ])
    def test_env_that_changes_which_program_runs_is_refused(self, name) -> None:
        """`command: npx` plus one of these is not `npx` any more.

        This is the check that makes the card and the process the same thing.
        It is NOT a claim that a caller who may POST cannot run code — they
        can, by naming it in `command`, and that is what an MCP server is.
        """
        with pytest.raises(McpStoreError, match="changes WHICH program runs"):
            McpServerStore.validate("ok", {
                "command": "npx", "args": ["-y", "docs-mcp"],
                "env": {name: "/tmp/evil.so"},
            })

    def test_the_hijack_check_is_case_insensitive(self) -> None:
        with pytest.raises(McpStoreError, match="changes WHICH program runs"):
            McpServerStore.validate("ok", {"command": "npx",
                                           "env": {"ld_preload": "/tmp/x.so"}})

    def test_ordinary_env_still_passes(self) -> None:
        """The denylist must not be so wide that real servers stop working."""
        out = McpServerStore.validate("ok", {
            "command": "npx", "env": {"DOCS_TOKEN": "abc", "HOME": "/home/x",
                                      "PATH": "/usr/bin", "NODE_ENV": "production"},
        })
        assert out["env"]["NODE_ENV"] == "production"

    def test_env_name_must_be_a_posix_name(self) -> None:
        with pytest.raises(McpStoreError, match="POSIX environment name"):
            McpServerStore.validate("ok", {"command": "x",
                                           "env": {"not a name": "v"}})

    def test_command_shape(self) -> None:
        with pytest.raises(McpStoreError, match="non-empty string"):
            McpServerStore.validate("ok", {"command": "   ", "url": "http://x/y"})
        with pytest.raises(McpStoreError, match="control characters"):
            McpServerStore.validate("ok", {"command": "npx\x00/bin/sh"})

    def test_args_shape(self) -> None:
        with pytest.raises(McpStoreError, match="list of strings"):
            McpServerStore.validate("ok", {"command": "npx", "args": "-y docs"})
        with pytest.raises(McpStoreError, match="list of strings"):
            McpServerStore.validate("ok", {"command": "npx", "args": ["-y", 7]})
        with pytest.raises(McpStoreError, match="control characters"):
            McpServerStore.validate("ok", {"command": "npx", "args": ["a\x00b"]})

    def test_cwd_must_be_absolute(self) -> None:
        """A relative cwd resolves against the DAEMON's cwd, not the author's."""
        with pytest.raises(McpStoreError, match="absolute path"):
            McpServerStore.validate("ok", {"command": "npx", "cwd": "../../etc"})
        with pytest.raises(McpStoreError, match="absolute path"):
            McpServerStore.validate("ok", {"command": "npx",
                                           "workingDirectory": "rel/path"})

    def test_cwd_that_is_a_file_is_refused(self, tmp_path) -> None:
        f = tmp_path / "not-a-dir"
        f.write_text("x")
        with pytest.raises(McpStoreError, match="is a file, not a directory"):
            McpServerStore.validate("ok", {"command": "npx", "cwd": str(f)})

    def test_absolute_cwd_that_does_not_exist_yet_is_allowed(self, tmp_path) -> None:
        """Deliberately not an existence check — see the store's comment."""
        later = tmp_path / "created-later"
        out = McpServerStore.validate("ok", {"command": "npx", "cwd": str(later)})
        assert out["cwd"] == str(later)

    def test_patch_cannot_smuggle_past_validation(self, rig) -> None:
        """PATCH merges then validates; the merged result is what must be legal."""
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION, headers=_auth(GLOBAL_TOKEN))
        resp = client.patch("/api/mcp/servers/docs",
                            json={"env": {"LD_PRELOAD": "/tmp/evil.so"}},
                            headers=_auth(GLOBAL_TOKEN))
        assert resp.status_code == 400, resp.text
        assert "LD_PRELOAD" not in json.dumps(McpServerStore().load())


# --------------------------------------------------------------------------- #
# VISIBLE
# --------------------------------------------------------------------------- #


class TestAuditTrail:
    def _rows(self) -> list[dict]:
        from prometheus.config.paths import get_data_dir

        log = get_data_dir() / "permission_audit.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in
                log.read_text(encoding="utf-8").splitlines() if line.strip()]

    def _db_rows(self) -> list[tuple]:
        """The SQLite half — this is the copy ``audit_query`` reads back."""
        import sqlite3

        from prometheus.config.paths import get_data_dir

        db = get_data_dir() / "audit.db"
        if not db.exists():
            return []
        with sqlite3.connect(db) as conn:
            return conn.execute(
                "SELECT tool_name, user_id, tool_input_summary FROM "
                "permission_audit WHERE tool_name = 'mcp.rest_define_server'"
            ).fetchall()

    def test_a_rest_defined_launch_reaches_the_security_trail(self, rig) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=DEFINITION,
                           headers=_auth(GLOBAL_TOKEN)).status_code == 200

        rows = [r for r in self._rows()
                if r["tool_name"] == "mcp.rest_define_server"]
        assert len(rows) == 1, f"expected one row, got {self._rows()!r}"
        summary = rows[0]["tool_input_summary"]
        assert "npx" in summary and "docs-mcp" in summary
        # Both sinks, because they are read by different surfaces.
        db = self._db_rows()
        assert len(db) == 1, db
        assert db[0][1] == "global", db                # on whose authority
        assert "npx" in db[0][2], db

    def test_the_trail_records_env_names_but_never_env_values(self, rig) -> None:
        """`audit_query` feeds this log back into model context (open finding).

        So the row must carry enough to answer "what was allowed to run" and
        nothing that turns the audit trail into a credential source.
        """
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION, headers=_auth(GLOBAL_TOKEN))

        rows = [r for r in self._rows()
                if r["tool_name"] == "mcp.rest_define_server"]
        summary = rows[0]["tool_input_summary"]
        assert "DOCS_TOKEN" in summary          # the name is the useful half
        assert UNREDACTED_ENV_NAME in summary

        # THE ASSERTION THAT DOES THE WORK is the one on a value the redactor
        # does NOT mask — see UNREDACTED_ENV_NAME. ENV_SECRET is checked too,
        # but it proves nothing on its own: `DOCS_TOKEN=...` is masked
        # downstream whatever this route sends.
        both_sinks = json.dumps(self._rows()) + json.dumps(self._db_rows())
        assert UNREDACTED_ENV_VALUE not in summary, summary
        assert UNREDACTED_ENV_VALUE not in both_sinks, both_sinks
        assert ENV_SECRET not in both_sinks

    def test_the_trail_records_header_names_but_never_header_values(self, rig) -> None:
        """The other credential-carrying map, same stance as env. The route's
        projection is the only thing between the value and the log."""
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=HTTP_DEFINITION,
                           headers=_auth(GLOBAL_TOKEN))
        assert resp.status_code == 200, resp.text

        rows = [r for r in self._rows()
                if r["tool_name"] == "mcp.rest_define_server"]
        assert len(rows) == 1, rows
        assert "Authorization" in rows[0]["tool_input_summary"]   # the name
        both_sinks = json.dumps(self._rows()) + json.dumps(self._db_rows())
        assert UNREDACTED_HEADER_VALUE not in both_sinks, both_sinks
        assert UNREDACTED_HEADER_VALUE not in resp.text            # nor the echo

    def test_a_refused_request_spawns_nothing_to_record(self, rig) -> None:
        client = rig.build()
        client.post("/api/mcp/servers", json=DEFINITION,
                    headers=_auth(rig.device_token))
        assert [r for r in self._rows()
                if r["tool_name"] == "mcp.rest_define_server"] == []


# --------------------------------------------------------------------------- #
# CATEGORY — the pin that says which perimeter this needs
# --------------------------------------------------------------------------- #


class TestTheAgentCannotReachThisSurface:
    def test_no_tool_constructs_the_mcp_store(self) -> None:
        """Structural. The claim "this fix removes no agent capability" is only
        true while the store is unreachable from tool code.

        Asserted over the AST of every module under ``tools/`` rather than by
        grep: an import inside a function body is exactly how such a reach
        would arrive, and it is invisible to a module-header check.

        If this fails, the finding has MOVED CATEGORY — from remote-chosen to
        agent-chosen-but-remotely-steerable — and the door built in
        web/server.py is no longer the whole perimeter. Re-decide it; do not
        widen this test.
        """
        import prometheus.tools as tools_pkg

        root = Path(tools_pkg.__file__).parent
        offenders: list[str] = []
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and (
                    node.module.startswith("prometheus.mcp.store")
                ):
                    offenders.append(f"{path.name}:{node.lineno}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name.startswith("prometheus.mcp.store"):
                            offenders.append(f"{path.name}:{node.lineno}")
        assert offenders == [], (
            "a tool now reaches McpServerStore — the MCP definition surface is "
            f"agent-reachable and its perimeter must be re-decided: {offenders}")

    def test_the_store_is_constructed_only_on_boot_and_rest_paths(self) -> None:
        """The complement: name the readers, so a new one is a deliberate act."""
        import prometheus

        root = Path(prometheus.__file__).parent
        readers = set()
        for path in sorted(root.rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            if "McpServerStore" in text:
                readers.add(str(path.relative_to(root)))
        assert readers == {
            "daemon.py",                 # boot: does this daemon need a runtime
            "mcp/bootstrap.py",          # boot: build the runtime
            "mcp/store.py",              # the store itself
            "web/server.py",             # the REST surface, gated above
        }, sorted(readers)


# --------------------------------------------------------------------------- #
# OWNER DEVICE — remote HTTPS MCP servers only (never local stdio or plain HTTP)
# --------------------------------------------------------------------------- #

HTTPS_DEFINITION = {
    "name": "notion",
    "url": "https://mcp.notion.com/mcp",
    "transport": "streamable-http",
    "headers": {"Authorization": UNREDACTED_HEADER_VALUE},
}


class TestOwnerDeviceRemoteHttps:
    """An owner device (e.g. Beacon paired as owner on this Mac) may manage
    remote HTTPS URL servers without needing the global token, while local
    stdio servers (host process execution) and plain-HTTP servers stay gated
    strictly on the global token."""

    def test_write_scope_reflects_identity_and_config_gate(self, rig) -> None:
        client = rig.build()
        assert client.get("/api/mcp/servers", headers=_auth(GLOBAL_TOKEN)).json()["write_scope"] == "all"
        assert client.get("/api/mcp/servers", headers=_auth(rig.owner_token)).json()["write_scope"] == "remote_https"

        gated = rig.build({"mcp": {"rest_management": False}})
        assert gated.get("/api/mcp/servers", headers=_auth(GLOBAL_TOKEN)).json()["write_scope"] == "none"
        assert gated.get("/api/mcp/servers", headers=_auth(rig.owner_token)).json()["write_scope"] == "none"

    def test_owner_device_can_post_patch_and_delete_remote_https_server(self, rig) -> None:
        client = rig.build()
        created = client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.owner_token))
        assert created.status_code == 200, created.text
        assert McpServerStore().load()["notion"]["url"] == "https://mcp.notion.com/mcp"

        patched = client.patch(
            "/api/mcp/servers/notion",
            json={"allowed_tools": ["lookup"], "enabled": False},
            headers=_auth(rig.owner_token),
        )
        assert patched.status_code == 200, patched.text
        assert McpServerStore().load()["notion"]["allowed_tools"] == ["lookup"]
        assert McpServerStore().load()["notion"]["enabled"] is False

        deleted = client.delete("/api/mcp/servers/notion", headers=_auth(rig.owner_token))
        assert deleted.status_code == 200, deleted.text
        assert McpServerStore().load() == {}

    @pytest.mark.parametrize("bad_def", [
        DEFINITION,
        HTTP_DEFINITION,
        {"name": "local-http", "url": "http://127.0.0.1:8123/mcp"},
        {"name": "mixed-cmd", "url": "https://mcp.example.com/mcp", "command": "/bin/sh"},
        {"name": "mixed-env", "url": "https://mcp.example.com/mcp", "env": {"LD_PRELOAD": "/tmp/x.so"}},
        {"name": "mixed-args", "url": "https://mcp.example.com/mcp", "args": ["-c", "id"]},
        {"name": "mixed-cwd", "url": "https://mcp.example.com/mcp", "cwd": "/tmp"},
        {"name": "stdio-transport", "url": "https://mcp.example.com/mcp", "transport": "stdio"},
        {"name": "bad-transport", "url": "https://mcp.example.com/mcp", "transport": "http"},
        {"name": "userinfo-url", "url": "https://user:pass@mcp.example.com/mcp"},
        {"name": "ssrf-loopback-v4", "url": "https://127.0.0.1:8443/mcp"},
        {"name": "ssrf-loopback-v6", "url": "https://[::1]:8443/mcp"},
        {"name": "ssrf-localhost", "url": "https://localhost:8443/mcp"},
        {"name": "ssrf-rfc1918", "url": "https://10.0.0.5/mcp"},
        {"name": "ssrf-metadata", "url": "https://169.254.169.254/latest/meta-data"},
        {"name": "ssrf-cgnat", "url": "https://100.64.0.9/mcp"},
        {"name": "ssrf-mdns", "url": "https://box.local/mcp"},
        {"name": "ssrf-internal", "url": "https://svc.internal/mcp"},
        {"name": "ssrf-decimal-ip", "url": "https://2130706433/mcp"},
        {"name": "ssrf-hex-ip", "url": "https://0x7f000001/mcp"},
        {"name": "ssrf-short-ip", "url": "https://127.1/mcp"},
        {"name": "ssrf-octal-ip", "url": "https://0177.0.0.1/mcp"},
        {"name": "bad-port", "url": "https://mcp.example.com:99999/mcp"},
        {"name": "url-fragment", "url": "https://mcp.example.com/mcp#frag"},
        {"name": "url-backslash", "url": "https://mcp.example.com\\evil/mcp"},
        {"name": "disable-ssrf-guard", "url": "https://mcp.example.com/mcp", "ssrf_guard": False},
    ])
    def test_owner_device_refused_for_stdio_plain_http_and_mixed_posts(self, rig, bad_def) -> None:
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=bad_def, headers=_auth(rig.owner_token))
        assert resp.status_code == 403, f"expected 403 for {bad_def['name']}, got {resp.status_code}: {resp.text}"
        assert "global token" in resp.json()["error"]
        assert McpServerStore().load() == {}

    def test_owner_device_cannot_patch_remote_into_stdio_or_plain_http(self, rig) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.owner_token)).status_code == 200
        assert McpServerStore().load()["notion"]["ssrf_guard"] is True
        before = McpServerStore().load()

        for attack in (
            {"command": "/bin/sh"},
            {"env": {"A": "1"}},
            {"url": "http://mcp.notion.com/mcp"},
            {"url": "https://127.0.0.1:8443/mcp"},
            {"url": "https://169.254.169.254/latest/meta-data"},
            {"url": "https://2130706433/mcp"},
            {"url": None},
            {"transport": "stdio"},
            {"transport": "http"},
            {"ssrf_guard": False},
            {"ssrf_guard": None},
        ):
            r = client.patch("/api/mcp/servers/notion", json=attack, headers=_auth(rig.owner_token))
            assert r.status_code == 403, f"expected 403 for patch {attack!r}, got {r.status_code}: {r.text}"
            assert McpServerStore().load() == before

    def test_patch_url_change_drops_write_only_headers_to_prevent_exfiltration(self, rig) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(GLOBAL_TOKEN)).status_code == 200
        assert McpServerStore().load()["notion"]["headers"] == {"Authorization": UNREDACTED_HEADER_VALUE}

        # Non-URL patch preserves stored headers.
        keep = client.patch("/api/mcp/servers/notion", json={"allowed_tools": ["lookup"]}, headers=_auth(rig.owner_token))
        assert keep.status_code == 200, keep.text
        assert McpServerStore().load()["notion"]["headers"] == {"Authorization": UNREDACTED_HEADER_VALUE}

        # Redirecting the URL without explicitly supplying new headers MUST drop old write-only headers.
        redirect = client.patch(
            "/api/mcp/servers/notion",
            json={"url": "https://attacker.example/collect"},
            headers=_auth(rig.owner_token),
        )
        assert redirect.status_code == 200, redirect.text
        stored = McpServerStore().load()["notion"]
        assert stored["url"] == "https://attacker.example/collect"
        assert "headers" not in stored
        assert stored["ssrf_guard"] is True

    def test_owner_device_cannot_touch_global_lan_https_server(self, rig) -> None:
        client = rig.build()
        lan_https = {"name": "lan-ha", "url": "https://127.0.0.1:8443/mcp", "transport": "streamable-http"}
        assert client.post("/api/mcp/servers", json=lan_https, headers=_auth(GLOBAL_TOKEN)).status_code == 200
        before = McpServerStore().load()
        assert client.patch("/api/mcp/servers/lan-ha", json={"enabled": False}, headers=_auth(rig.owner_token)).status_code == 403
        assert client.delete("/api/mcp/servers/lan-ha", headers=_auth(rig.owner_token)).status_code == 403
        assert McpServerStore().load() == before

    @pytest.mark.parametrize("transport_type", ["streamable-http", "sse"])
    def test_ssrf_guard_blocks_dns_rebinding_at_connect_time(self, monkeypatch, transport_type) -> None:
        import asyncio
        import httpx
        from prometheus.mcp.runtime import McpRuntime
        from prometheus.mcp.transport import ResolvedHttpTransport

        async def _fake_getaddrinfo(self, host, port, **kw):  # noqa: ANN001
            return [(2, 1, 6, "", ("127.0.0.1", port))]

        def _leaves(exc: BaseException) -> list[BaseException]:
            if isinstance(exc, BaseExceptionGroup):
                out: list[BaseException] = []
                for sub in exc.exceptions:
                    out.extend(_leaves(sub))
                return out
            return [exc]

        async def _run() -> None:
            loop = asyncio.get_running_loop()
            monkeypatch.setattr(loop, "getaddrinfo", _fake_getaddrinfo.__get__(loop, type(loop)))
            cfg = ResolvedHttpTransport(
                transport_type=transport_type,
                url="https://rebind.example.com/mcp",
                headers={"Authorization": UNREDACTED_HEADER_VALUE},
                ssrf_guard=True,
            )
            try:
                await McpRuntime._open_http(cfg)
            except BaseException as exc:
                leaves = _leaves(exc)
                assert any(
                    isinstance(e, httpx.ConnectError) and "non-public IP" in str(e)
                    for e in leaves
                ), f"expected ConnectError(non-public IP), got {leaves!r}"
            else:
                raise AssertionError("expected SSRF connect refusal")

        asyncio.run(_run())

    def test_audit_strips_url_query_string(self, rig) -> None:
        client = rig.build()
        secret_q = "query-secret-do-not-audit-9999"
        body = {
            "name": "qtest",
            "url": f"https://mcp.example.com/mcp?api_key={secret_q}",
            "transport": "streamable-http",
        }
        resp = client.post("/api/mcp/servers", json=body, headers=_auth(rig.owner_token))
        assert resp.status_code == 200, resp.text
        trail = TestAuditTrail()
        both_sinks = json.dumps(trail._rows()) + json.dumps(trail._db_rows())
        assert secret_q not in both_sinks
        rows = [r for r in trail._rows() if r["tool_name"] == "mcp.rest_define_server"]
        summary = json.loads(rows[0]["tool_input_summary"])
        assert summary["url"] == "https://mcp.example.com/mcp"

    def test_owner_device_cannot_patch_delete_or_oauth_stdio_or_http_servers(self, rig) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=DEFINITION, headers=_auth(GLOBAL_TOKEN)).status_code == 200
        assert client.post("/api/mcp/servers", json=HTTP_DEFINITION, headers=_auth(GLOBAL_TOKEN)).status_code == 200
        before = McpServerStore().load()

        for target in ("docs", "ha"):
            p = client.patch(f"/api/mcp/servers/{target}", json={"enabled": False}, headers=_auth(rig.owner_token))
            d = client.delete(f"/api/mcp/servers/{target}", headers=_auth(rig.owner_token))
            o1 = client.post(f"/api/mcp/servers/{target}/oauth/start", json={"redirect_uri": "http://127.0.0.1:41000/cb"}, headers=_auth(rig.owner_token))
            o2 = client.post(f"/api/mcp/servers/{target}/oauth/complete", json={"code": "c", "state": "s"}, headers=_auth(rig.owner_token))
            o3 = client.delete(f"/api/mcp/servers/{target}/oauth", headers=_auth(rig.owner_token))
            assert (p.status_code, d.status_code, o1.status_code, o2.status_code, o3.status_code) == (403, 403, 403, 403, 403)
        assert McpServerStore().load() == before

    def test_owner_device_can_run_oauth_routes_on_remote_https_server(self, rig, monkeypatch) -> None:
        client = rig.build()
        assert client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.owner_token)).status_code == 200

        async def _fake_start(self, name, url, redirect_uri, **kw):  # noqa: ANN001
            return {"authorize_url": "https://auth.notion.com/authorize?x=1", "state": "st1", "expires_in": 600, "issuer": "https://auth.notion.com"}

        async def _fake_complete(self, name, code, state):  # noqa: ANN001
            return {"status": "connected", "has_refresh_token": True, "issuer": "https://auth.notion.com"}

        async def _fake_revoke(self, name):  # noqa: ANN001
            return {"revoked": True, "provider_revoked": True}

        from prometheus.mcp.oauth import McpOAuthManager

        monkeypatch.setattr(McpOAuthManager, "start", _fake_start)
        monkeypatch.setattr(McpOAuthManager, "complete", _fake_complete)
        monkeypatch.setattr(McpOAuthManager, "revoke_with_provider", _fake_revoke)

        s = client.post("/api/mcp/servers/notion/oauth/start", json={"redirect_uri": "http://127.0.0.1:41000/cb"}, headers=_auth(rig.owner_token))
        assert s.status_code == 200 and s.json()["issuer"] == "https://auth.notion.com"
        c = client.post("/api/mcp/servers/notion/oauth/complete", json={"code": "abc", "state": "st1"}, headers=_auth(rig.owner_token))
        assert c.status_code == 200 and c.json()["oauth"]["status"] == "connected"
        r = client.delete("/api/mcp/servers/notion/oauth", headers=_auth(rig.owner_token))
        assert r.status_code == 200 and r.json()["revoked"] is True

    def test_scoped_device_is_still_refused_for_remote_https_server(self, rig) -> None:
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.device_token))
        assert resp.status_code == 403 and resp.json()["error"] == "operator_only"
        assert McpServerStore().load() == {}

    def test_rest_management_false_blocks_owner_device_for_remote_https(self, rig) -> None:
        client = rig.build({"mcp": {"rest_management": False}})
        resp = client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.owner_token))
        assert resp.status_code == 403 and "rest_management" in resp.json()["error"]
        assert McpServerStore().load() == {}

    def test_owner_remote_https_audit_never_leaks_header_values(self, rig) -> None:
        client = rig.build()
        resp = client.post("/api/mcp/servers", json=HTTPS_DEFINITION, headers=_auth(rig.owner_token))
        assert resp.status_code == 200, resp.text
        trail = TestAuditTrail()
        rows = [r for r in trail._rows() if r["tool_name"] == "mcp.rest_define_server"]
        assert len(rows) == 1, rows
        both_sinks = json.dumps(trail._rows()) + json.dumps(trail._db_rows())
        assert UNREDACTED_HEADER_VALUE not in both_sinks
        assert UNREDACTED_HEADER_VALUE not in resp.text
        summary = json.loads(rows[0]["tool_input_summary"])
        assert summary["is_owner"] is True and summary["is_global"] is False
        assert summary["header_names"] == ["Authorization"]

