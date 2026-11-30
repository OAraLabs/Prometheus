"""The Serve name is one of the daemon's own names for the v2 identity challenge (HTTPS over Tailscale, "D5").

A phone that has no pin yet pairs over ``https://<name>`` and asks the daemon to sign the host it dialled
(``POST /api/identity/challenge`` v2). The daemon signs only for its OWN names, so without this the phone is told
``421 host_not_mine`` and the Serve path does not pair at all unless the owner also lists the name under
``web.identity_hosts`` by hand.

Held here (Will's ruling, 2026-11-12: never ``*.ts.net`` as a whole, never a suffix, never inferred):

  * the configured ``web.tailscale.name`` is an own name, and only while the block is valid and enabled (the same
    conditions under which the daemon answers a relayed request at all);
  * nothing else under ``ts.net`` is: not another machine on the tailnet, not the tailnet's own name, not a name with a
    different suffix;
  * the answer is the ordinary v2 answer: a client that requires v2 accepts it for the name it dialled.
"""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("cryptography")

from tests.test_identity_challenge_binds_host import _ask, _client, _nonce, accepts_v2  # noqa: E402

from prometheus.config.node_identity import ensure_node_identity, set_instance_id  # noqa: E402
from prometheus.web.identity_challenge import identity_hosts, is_own_name  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

NAME = "studio.tail1234.ts.net"
TOKEN = "tailscale-identity-test-token-not-real"


@pytest.fixture(autouse=True)
def _identity():
    ensure_node_identity()
    set_instance_id("550e8400-e29b-41d4-a716-446655440000")
    yield
    set_instance_id(None)


def _config(**block) -> dict:
    return {"web": {"api_token": TOKEN, "tailscale": {"enabled": True, "name": NAME, "rest_port": 8443,
                                                      "ws_port": 8444, **block}}}


def _own(host: str, config: dict) -> bool:
    return is_own_name(host, local_ip="127.0.0.1", extra_hosts=identity_hosts(config))


def test_the_configured_serve_name_is_an_own_name():
    assert NAME in identity_hosts(_config())
    assert _own(NAME, _config())


@pytest.mark.parametrize("config", [
    {"web": {"api_token": TOKEN, "tailscale": {"enabled": False, "name": NAME}}},         # off
    {"web": {"api_token": TOKEN, "tailscale": {"name": NAME}}},                             # never enabled
    {"web": {"tailscale": {"enabled": True, "name": NAME}}},                                # no API token: block is off
    {"web": {"api_token": TOKEN, "tailscale": {"enabled": True, "name": "Studio.tail1234.ts.net"}}},   # bad name
    {"web": {"api_token": TOKEN, "tailscale": {"enabled": True, "name": "*.tail1234.ts.net"}}},
    {"web": {"api_token": TOKEN, "tailscale": {"enabled": True, "name": NAME, "rest_port": 8443, "ws_port": 8443}}},
    {"web": {"api_token": TOKEN, "tailscale": {"enabled": True, "name": NAME}, "trusted_proxies": ["127.0.0.1"]}},
    {"web": {"api_token": TOKEN, "tailscale": "studio.tail1234.ts.net"}},
    {"web": {"api_token": TOKEN}},
    {},
])
def test_a_block_that_is_off_or_invalid_adds_no_name(config, monkeypatch):
    monkeypatch.delenv("PROMETHEUS_API_TOKEN", raising=False)
    assert NAME not in identity_hosts(config)
    assert not _own(NAME, config)


@pytest.mark.parametrize("host", [
    "other.tail1234.ts.net",             # another machine on the same tailnet
    "tail1234.ts.net",                   # the tailnet's own name
    "studio.tail9999.ts.net",            # the same machine name on another tailnet
    "studio.tail1234.ts.net.evil.test",  # the name as a prefix
    "xstudio.tail1234.ts.net",
    "ts.net",
])
def test_nothing_else_under_ts_net_is_an_own_name(host):
    assert not _own(host, _config())


def test_the_user_list_and_the_serve_name_are_both_kept():
    config = _config()
    config["web"]["identity_hosts"] = ["proxy.example.com"]
    assert {NAME, "proxy.example.com"} <= identity_hosts(config)


def test_the_phone_is_signed_for_the_name_it_dialled_through_serve():
    nonce = _nonce()
    client = _client(create_app(_config()), base=f"http://{NAME}:8443")
    r = _ask(client, nonce=nonce, host=NAME)
    assert r.status_code == 200, r.text
    assert accepts_v2(r.json(), nonce=nonce, dialled=NAME)


def test_without_the_block_the_same_request_is_still_refused():
    client = _client(create_app({"web": {"api_token": TOKEN}}), base=f"http://{NAME}:8443")
    r = _ask(client, host=NAME)
    assert r.status_code == 421 and r.json()["error"] == "host_not_mine"


def test_another_name_through_the_same_daemon_is_still_refused():
    other = "other.tail1234.ts.net"
    client = _client(create_app(_config()), base=f"http://{other}:8443")
    r = _ask(client, host=other)
    assert r.status_code == 421 and r.json()["error"] == "host_not_mine"
