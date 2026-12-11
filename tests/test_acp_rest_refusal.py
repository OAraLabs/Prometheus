"""ACP device credentials are refused on EVERY /api and /v1 REST route.

Mirrors the bridge-path refusal in ``web/ws_server.py``: a device enrolled with
``platform == "acp"`` may only connect to ``/acp``. Presenting its bearer token
to any ``/api/*`` or ``/v1/*`` REST route returns HTTP 403
``{"error": "acp_device_rest_refused"}``, while a scoped phone device
(``platform == "ios"``) keeps its full ``SCOPED_ALLOWED`` surface.
"""

from __future__ import annotations

import secrets
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.web.route_access import SCOPED_ALLOWED  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402


def _materialize(template: str, *, device_id: str) -> str:
    return (
        template.replace("{device_id}", device_id)
        .replace("{session_id}", "desktop:test-session")
        .replace("{project_id}", "proj-1")
        .replace("{task_id}", "task-1")
        .replace("{request_id}", "req-1")
    )


_ACP_REFUSED_ROUTES: list[tuple[str, str]] = sorted(SCOPED_ALLOWED) + [
    ("GET", "/v1/models"),
    ("POST", "/v1/chat/completions"),
]


@pytest.fixture(scope="module")
def rest_env(tmp_path_factory: pytest.TempPathFactory):
    tmp: Path = tmp_path_factory.mktemp("acp_rest_refusal")
    devices = DeviceStore(tmp / "devices.db")
    acp = devices.mint("editor", "acp")
    phone = devices.mint("phone", "ios")
    # Even an ACP device marked for computer use or minted as owner must still be refused on REST.
    acp_marked = devices.mint("editor-marked", "acp")
    devices.set_computer(acp_marked["id"], True, by="test")
    acp_owner = devices.mint_owner("editor-owner", "acp", by="test")
    app = create_app(
        {"web": {"enabled": True, "api_token": secrets.token_urlsafe(24)}},
        device_store=devices,
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        yield {
            "client": client,
            "acp_id": acp["id"],
            "acp_headers": {"Authorization": f"Bearer {acp['token']}"},
            "acp_marked_headers": {"Authorization": f"Bearer {acp_marked['token']}"},
            "acp_owner_headers": {"Authorization": f"Bearer {acp_owner['token']}"},
            "phone_id": phone["id"],
            "phone_headers": {"Authorization": f"Bearer {phone['token']}"},
        }


@pytest.mark.parametrize(
    "method,template",
    _ACP_REFUSED_ROUTES,
    ids=lambda item: f"{item}" if isinstance(item, str) else str(item),
)
def test_acp_device_refused_on_every_scoped_and_v1_rest_route(rest_env, method: str, template: str):
    path = _materialize(template, device_id=rest_env["acp_id"])
    resp = rest_env["client"].request(method, path, headers=rest_env["acp_headers"])
    assert resp.status_code == 403, f"{method} {path} returned {resp.status_code}: {resp.text}"
    assert resp.json().get("error") == "acp_device_rest_refused", resp.text


def test_marked_and_owner_acp_devices_still_refused_on_rest(rest_env):
    for hdr_key in ("acp_marked_headers", "acp_owner_headers"):
        for method, path in (
            ("GET", "/api/sessions"),
            ("GET", "/api/devices"),
            ("GET", "/api/computer/apps"),
            ("GET", "/v1/models"),
        ):
            resp = rest_env["client"].request(method, path, headers=rest_env[hdr_key])
            assert resp.status_code == 403, f"{hdr_key} {method} {path} returned {resp.status_code}"
            assert resp.json().get("error") == "acp_device_rest_refused"


def test_scoped_phone_keeps_working_on_the_same_routes(rest_env):
    """Positive control: refusing platform='acp' does not break scoped phone devices."""
    client = rest_env["client"]
    headers = rest_env["phone_headers"]

    for path in ("/api/sessions", "/api/devices", "/api/approvals", "/api/pause"):
        resp = client.get(path, headers=headers)
        assert resp.status_code == 200, f"GET {path} failed for scoped phone: {resp.status_code} {resp.text}"

    # /api/search reaches its handler (not refused by bearer/scope middleware).
    search = client.post("/api/search", headers=headers, json={"query": "hello"})
    assert search.status_code != 403, f"POST /api/search refused for scoped phone: {search.text}"
    if search.headers.get("content-type", "").startswith("application/json"):
        assert search.json().get("error") != "acp_device_rest_refused"
