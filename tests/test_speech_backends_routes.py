"""Voice backends set from the owner's apps (speech/backends.py, speech/backend_changes.py, web/speech_backends_routes.py).

Real throughout: ``create_app``, the bearer middleware and its device tokens, ``route_access``, the env file (under
the test's own ``PROMETHEUS_ENV_FILE``) and a real prometheus.yaml on disk. The stand-ins are the servers: two fake
voice boxes (the OpenAI audio API, ``tests/support/fake_voice_box.py``) and a fake ElevenLabs built from its
text-to-speech contract (``POST /v1/text-to-speech/{voice}?output_format=pcm_24000``, ``xi-api-key``).
"""

from __future__ import annotations

import ipaddress
import json
import logging
import os
import secrets
from pathlib import Path

import httpx
import pytest
import yaml

pytest.importorskip("fastapi")

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.config.env_file import parse_env_file  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.infra import voice_remote  # noqa: E402
from prometheus.speech import backends as backends_mod  # noqa: E402
from prometheus.speech import voice as voice_mod  # noqa: E402
from prometheus.web import route_access  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402
from tests.support.fake_voice_box import FakeVoiceBox, wav_of  # noqa: E402

GLOBAL = "backends-global-" + secrets.token_hex(8)
KEY = "box-key-" + secrets.token_hex(8)
KEY2 = "box-key-two-" + secrets.token_hex(8)
XI_KEY = "xi-key-" + secrets.token_hex(8)
VOICE_ID = "JBFqnCBsd6RMkjVDRZzb"
BOX = "http://127.0.0.1:8015"
BOX2 = "http://127.0.0.1:8016"
ROUTES = {("GET", "/api/speech/backends"), ("PUT", "/api/speech/backends"),
          ("POST", "/api/speech/backends/{backend_id}/test")}
VARIABLE = backends_mod.KEY_PREFIX
TEMPLATE = "# the owner's own comment\nweb:\n  api_token: \"{token}\"\n# voice below\nspeech:\n  settings:\n    allow_remote: false\n"


class FakeElevenLabs:
    """ElevenLabs text-to-speech, from its contract: raw 16-bit PCM for ``output_format=pcm_24000``."""

    def __init__(self, key: str) -> None:
        self.key = key
        self.requests: list[httpx.Request] = []
        self.status: int | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path == "/":
            return httpx.Response(200, json={"status": "ok"})
        if request.method != "POST" or not request.url.path.startswith("/v1/text-to-speech/"):
            return httpx.Response(404, json={"detail": "not found"})
        if self.status is not None:
            return httpx.Response(self.status, json={"detail": {"message": f"bad thing near {self.key}"}})
        if request.headers.get("xi-api-key") != self.key:
            return httpx.Response(401, json={"detail": {"status": "invalid_api_key"}})
        if request.url.params.get("output_format") != "pcm_24000":
            return httpx.Response(400, json={"detail": "output_format"})
        body = json.loads(request.content)
        return httpx.Response(200, content=wav_of(body["text"])[44:], headers={"content-type": "audio/pcm"})


class Net:
    """Every server the daemon can reach in these tests, by host and port."""

    def __init__(self) -> None:
        self.box = FakeVoiceBox(key=KEY)
        self.box2 = FakeVoiceBox(key=KEY2)
        self.eleven = FakeElevenLabs(XI_KEY)
        self.elsewhere: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        host, port = request.url.host, request.url.port
        if host == "api.elevenlabs.io":
            return self.eleven.handler(request)
        if host == "127.0.0.1" and port == 8015:
            return self.box.handler(request)
        if host == "127.0.0.1" and port == 8016:
            return self.box2.handler(request)
        self.elsewhere.append(request)
        raise httpx.ConnectError("no such server", request=request)


@pytest.fixture
def net(monkeypatch):
    fake = Net()
    real = httpx.AsyncClient
    monkeypatch.setattr(voice_mod, "_client",
                        lambda timeout: real(transport=httpx.MockTransport(fake.handler), timeout=timeout))
    return fake


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in list(os.environ):
        if name.startswith(VARIABLE):
            monkeypatch.delenv(name, raising=False)
    yield
    for name in list(os.environ):
        if name.startswith(VARIABLE):
            os.environ.pop(name, None)


@pytest.fixture
def resolve(monkeypatch):
    """Name resolution for the plain-HTTP key rule: a table, so no test depends on real DNS."""
    table: dict[str, list[str]] = {}
    from prometheus.infra import pieces

    monkeypatch.setattr(pieces, "_resolve", lambda host: table.get(host, [host] if host[0].isdigit() else []))
    return table


class World:
    def __init__(self, tmp_path: Path, extra_yaml: str = "") -> None:
        self.path = tmp_path / "prometheus.yaml"
        self.path.write_text(TEMPLATE.format(token=GLOBAL) + extra_yaml)
        config = yaml.safe_load(self.path.read_text())
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.app = create_app(config, session_mgr=SessionManager(), device_store=self.devices)
        self.app.state.config_path = str(self.path)
        self.phone = self.devices.mint("phone", "ios")
        self.owner = self.devices.mint_owner("owner-mac", "macos", by="test")

    def client(self, who: str = "owner") -> httpx.AsyncClient:
        token = {"op": GLOBAL, "phone": self.phone["token"], "owner": self.owner["token"]}[who]
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test",
                                 headers={"Authorization": f"Bearer {token}"}, timeout=10)

    def saved(self) -> dict:
        return yaml.safe_load(self.path.read_text())["speech"]["backends"]


@pytest.fixture
def world(tmp_path, net, resolve):
    return World(tmp_path)


def env() -> dict[str, str]:
    return parse_env_file()


def _clean(text: str) -> None:
    for secret in (KEY, KEY2, XI_KEY, VARIABLE, "Bearer"):
        assert secret not in text, f"{secret!r} leaked into {text[:400]}"


@pytest.fixture(autouse=True)
def _no_secret_in_logs(caplog):
    caplog.set_level(logging.DEBUG)
    yield
    # Every phase: at teardown caplog.records holds only the teardown's own records (review 2).
    records = [r for phase in ("setup", "call") for r in caplog.get_records(phase)] + caplog.records
    assert records or True
    for record in records:
        _clean(record.getMessage())


def test_the_log_check_sees_what_a_test_logs(caplog):
    """The fixture above is only worth something if it reads the call phase: prove it does."""
    logging.getLogger("prometheus.speech").error("a line in the call phase")
    assert any("call phase" in r.getMessage() for r in caplog.get_records("call"))


async def put(c: httpx.AsyncClient, half: str, rows: list) -> httpx.Response:
    resp = await c.put("/api/speech/backends", json={"half": half, "backends": rows})
    _clean(resp.text)
    return resp


async def speak_lines(c: httpx.AsyncClient, text: str = "Hello there.") -> list[dict]:
    resp = await c.post("/api/speech/speak", json={"text": text})
    assert resp.status_code == 200, resp.text
    return [json.loads(line) for line in resp.text.splitlines() if line]


# --------------------------------------------------------------------------- access


def test_the_routes_are_the_owners_only():
    assert ROUTES <= route_access.OPERATOR_ONLY
    assert not ROUTES & route_access.SCOPED_ALLOWED
    for method, path in ROUTES:
        assert not route_access.is_scoped_allowed(method, path.replace("{backend_id}", "tts1"))


@pytest.mark.asyncio
async def test_a_chat_only_phone_is_refused_and_nothing_is_written(world, net):
    before = world.path.read_text()
    async with world.client("phone") as c:
        assert (await c.get("/api/speech/backends")).status_code == 403
        resp = await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
        assert resp.status_code == 403 and resp.json()["error"] == "operator_only"
        assert (await c.post("/api/speech/backends/tts1/test")).status_code == 403
    assert world.path.read_text() == before and not any(k.startswith(VARIABLE) for k in env())
    assert net.box.requests == []


# --------------------------------------------------------------------------- read


@pytest.mark.asyncio
async def test_nothing_set(world):
    async with world.client("op") as c:
        resp = await c.get("/api/speech/backends")
    body = resp.json()
    assert resp.status_code == 200 and resp.headers["cache-control"] == "no-store"
    assert body["version"] == 1 and body["limits"] == {"backends_per_half": 4}
    assert set(body["presets"]) == {"oara_voice", "openai_compatible", "elevenlabs"}
    assert body["presets"]["elevenlabs"]["halves"] == ["tts"]
    assert body["stt"] == body["tts"] == {"source": "none", "editable": True, "backends": []}


@pytest.mark.asyncio
async def test_a_half_prometheus_yaml_sets_is_read_only(tmp_path, net, resolve):
    world = World(tmp_path, f"tts:\n  url: \"http://user:{KEY}@127.0.0.1:8015/v1?token={KEY}\"\n")
    async with world.client() as c:
        view = (await c.get("/api/speech/backends")).json()
        resp = await put(c, "tts", [{"preset": "oara_voice"}])
    assert view["tts"]["source"] == "prometheus.yaml" and view["tts"]["editable"] is False
    row = view["tts"]["backends"][0]
    assert row["id"] == "config" and row["url"] == "http://127.0.0.1:8015" and row["allow_remote"] is None
    assert view["stt"]["source"] == "none"
    assert resp.status_code == 409 and resp.json()["error"] == "set_in_config"
    _clean(json.dumps(view))


# --------------------------------------------------------------------------- saving


@pytest.mark.asyncio
async def test_save_an_oara_voice_backend_with_a_key(world, net):
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice", "api_key": f"  {KEY} "}])
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["changed"] == ["tts1"]
        row = body["tts"]["backends"][0]
        assert row == {"id": "tts1", "preset": "oara_voice", "url": BOX, "model": None, "voice": None,
                       "allow_remote": False, "where": "this_computer", "key_set": True, "state": "unknown",
                       "active": True}
        lines = await speak_lines(c)
    assert env()[f"{VARIABLE}TTS1"] == KEY
    assert world.saved() == {"stt": [], "tts": [{"id": "tts1", "preset": "oara_voice", "url": BOX}],
                             "minted": {"stt": 0, "tts": 1}}
    text = world.path.read_text()
    assert "# the owner's own comment" in text and "# voice below" in text and KEY not in text
    assert lines[0] == {"type": "start", "version": 1, "mime": "audio/wav", "backend": "tts1", "fallback": False}
    assert lines[-1]["reason"] == "complete" and any(line["type"] == "phrase" for line in lines)
    spoken = [r for r in net.box.requests if r.url.path == "/v1/audio/speech"]
    assert spoken and spoken[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.asyncio
async def test_an_openai_compatible_backend_needs_its_url_and_model(world):
    async with world.client() as c:
        no_url = await put(c, "stt", [{"preset": "openai_compatible", "model": "whisper-1"}])
        no_model = await put(c, "stt", [{"preset": "openai_compatible", "url": BOX2}])
        good = await put(c, "stt", [{"preset": "openai_compatible", "url": BOX2 + "/v1/", "model": "whisper-1",
                                     "api_key": KEY2}])
    assert no_url.json()["error"] == "url_required" and no_model.json()["error"] == "model_required"
    assert good.status_code == 200
    assert good.json()["stt"]["backends"][0]["url"] == BOX2


@pytest.mark.asyncio
async def test_elevenlabs(world, net):
    async with world.client() as c:
        assert (await put(c, "stt", [{"preset": "elevenlabs", "voice": VOICE_ID, "allow_remote": True,
                                      "api_key": XI_KEY}])).json()["error"] == "preset_not_for_half"
        assert (await put(c, "tts", [{"preset": "elevenlabs", "voice": VOICE_ID,
                                      "api_key": XI_KEY}])).json()["error"] == "remote_backend"
        assert (await put(c, "tts", [{"preset": "elevenlabs", "voice": VOICE_ID,
                                      "allow_remote": True}])).json()["error"] == "key_required"
        assert (await put(c, "tts", [{"preset": "elevenlabs", "allow_remote": True,
                                      "api_key": XI_KEY}])).json()["error"] == "voice_required"
        assert (await put(c, "tts", [{"preset": "elevenlabs", "url": BOX, "voice": VOICE_ID, "allow_remote": True,
                                      "api_key": XI_KEY}])).json()["error"] == "url_fixed"
        resp = await put(c, "tts", [{"preset": "elevenlabs", "voice": VOICE_ID, "allow_remote": True,
                                     "api_key": XI_KEY}])
        assert resp.status_code == 200, resp.text
        row = resp.json()["tts"]["backends"][0]
        assert row["url"] == "https://api.elevenlabs.io" and row["where"] == "remote" and row["key_set"] is True
        lines = await speak_lines(c, "One. Two.")
        settings = await c.get("/api/speech/settings")
    calls = [r for r in net.eleven.requests if r.method == "POST"]
    assert calls and calls[0].url.path == f"/v1/text-to-speech/{VOICE_ID}"
    assert calls[0].url.params["output_format"] == "pcm_24000"
    assert calls[0].headers["xi-api-key"] == XI_KEY and "authorization" not in calls[0].headers
    assert json.loads(calls[0].content)["model_id"] == "eleven_flash_v2_5"
    phrases = [line for line in lines if line["type"] == "phrase"]
    import base64
    audio = base64.b64decode(phrases[0]["audio"])
    assert audio[:4] == b"RIFF" and audio[8:12] == b"WAVE"
    assert lines[-1]["reason"] == "complete"
    assert settings.status_code == 501 and settings.json()["error"] == "settings_not_supported"


@pytest.mark.asyncio
@pytest.mark.parametrize("url, code", [
    ("http://user:pw@127.0.0.1:8015", "url_credentials"),
    ("http://127.0.0.1:8015?key=x", "bad_url"),
    ("http://127.0.0.1:8015/#x", "bad_url"),
    ("http://127.0.0.1:8015/v1/audio/speech", "bad_url"),
    ("ftp://127.0.0.1", "bad_url"),
    ("127.0.0.1:8015", "bad_url"),
    (7, "bad_url"),
    ("http://10.0.0.5:8015", "remote_backend"),
    ("http://box.example:8015", "remote_backend"),
    ("http://localhost.example:8015", "remote_backend"),
])
async def test_url_rules(world, url, code):
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "openai_compatible", "url": url, "model": "tts-1"}])
    assert resp.json()["error"] == code, resp.text
    assert resp.status_code == (403 if code == "remote_backend" else 400)
    assert "backends" not in (yaml.safe_load(world.path.read_text()).get("speech") or {})


@pytest.mark.asyncio
async def test_a_key_over_plain_http_goes_only_to_loopback_or_a_mesh_ip(world, resolve):
    """A name is never trusted with a key over plain HTTP, even one that resolves to a mesh address now (review 2):
    what it resolves to can change after it is saved."""
    mesh_ip = str(ipaddress.IPv4Address((100 << 24) | (101 << 16) | 258))  # a mesh VPN address
    resolve["box.tail"] = [mesh_ip]
    rows = lambda url, **kw: [{"preset": "openai_compatible", "url": url, "model": "tts-1",  # noqa: E731
                               "allow_remote": True, **kw}]
    async with world.client() as c:
        public = await put(c, "tts", rows("http://203.0.113.9:8000", api_key=KEY))
        lan = await put(c, "tts", rows("http://192.168.1.20:8000", api_key=KEY))
        name = await put(c, "tts", rows("http://box.tail:8000", api_key=KEY))
        no_key = await put(c, "tts", rows("http://box.tail:8000"))
        mesh = await put(c, "tts", rows(f"http://{mesh_ip}:8000", api_key=KEY))
        tls = await put(c, "tts", rows("https://203.0.113.9", api_key=KEY))
        tls_name = await put(c, "tts", rows("https://box.tail", api_key=KEY))
    assert [r.json().get("error") for r in (public, lan, name)] == ["plaintext_key"] * 3
    assert no_key.status_code == mesh.status_code == tls.status_code == tls_name.status_code == 200
    assert mesh.json()["tts"]["backends"][0]["where"] == "mesh"
    assert tls.json()["tts"]["backends"][0]["where"] == "remote"


@pytest.mark.asyncio
async def test_the_key_is_kept_replaced_and_cleared(world):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
        kept = await put(c, "tts", [{"id": "tts1", "voice": "af_bella"}])
        assert kept.json()["tts"]["backends"][0]["key_set"] is True and env()[f"{VARIABLE}TTS1"] == KEY
        replaced = await put(c, "tts", [{"id": "tts1", "api_key": KEY2}])
        assert replaced.json()["changed"] == ["tts1"] and env()[f"{VARIABLE}TTS1"] == KEY2
        assert os.environ[f"{VARIABLE}TTS1"] == KEY2
        both = await put(c, "tts", [{"id": "tts1", "api_key": KEY, "clear_key": True}])
        assert both.json()["error"] == "invalid_body"
        cleared = await put(c, "tts", [{"id": "tts1", "clear_key": True}])
        assert cleared.json()["tts"]["backends"][0]["key_set"] is False
    assert f"{VARIABLE}TTS1" not in env() and f"{VARIABLE}TTS1" not in os.environ
    assert world.saved()["tts"] == [{"id": "tts1", "preset": "oara_voice", "url": BOX, "voice": "af_bella"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["", "has space", 'quo"te', "back\\slash", "dollar$x", "tick`x", "line\nbreak",
                                 "x" * 4097, 7])
async def test_a_bad_key_is_refused(world, key):
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice", "api_key": key}])
    assert resp.status_code == 400 and resp.json()["error"] in ("bad_key", "invalid_body")
    assert not any(k.startswith(VARIABLE) for k in env())


@pytest.mark.asyncio
async def test_a_changed_address_never_takes_the_old_key_along(world):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
        moved = await put(c, "tts", [{"id": "tts1", "url": BOX2}])
        assert moved.status_code == 409 and moved.json()["error"] == "key_for_other_host"
        assert world.saved()["tts"][0]["url"] == BOX
        with_key = await put(c, "tts", [{"id": "tts1", "url": BOX2, "api_key": KEY2}])
        # A new address is a new backend: a new id and variable; the old one goes, with its key.
        assert with_key.status_code == 200 and with_key.json()["changed"] == ["tts1", "tts2"]
        assert [r["id"] for r in with_key.json()["tts"]["backends"]] == ["tts2"]
        assert env()[f"{VARIABLE}TTS2"] == KEY2 and f"{VARIABLE}TTS1" not in env()
        assert f"{VARIABLE}TTS1" not in os.environ
        cleared = await put(c, "tts", [{"id": "tts2", "url": BOX, "clear_key": True}])
        assert cleared.status_code == 200 and cleared.json()["tts"]["backends"][0]["id"] == "tts3"
        assert not any(k.startswith(VARIABLE) for k in env())


@pytest.mark.asyncio
async def test_a_new_backend_never_inherits_a_key_left_under_its_variable(world, tmp_path):
    with open(tmp_path / "prom-env", "a") as fh:
        fh.write(f"{VARIABLE}TTS1={KEY}\n")
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice"}])
    assert resp.json()["tts"]["backends"][0]["key_set"] is False
    assert f"{VARIABLE}TTS1" not in env()


@pytest.mark.asyncio
async def test_a_backend_left_out_is_removed_with_its_key(world):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
        assert set(k for k in env() if k.startswith(VARIABLE)) == {f"{VARIABLE}TTS1", f"{VARIABLE}TTS2"}
        resp = await put(c, "tts", [{"id": "tts2"}])
        assert resp.json()["changed"] == ["tts1"]
        assert [r["id"] for r in resp.json()["tts"]["backends"]] == ["tts2"]
        added = await put(c, "tts", [{"id": "tts2"}, {"preset": "oara_voice"}])
        assert [r["id"] for r in added.json()["tts"]["backends"]] == ["tts2", "tts3"]  # tts1 is never used again
        emptied = await put(c, "tts", [])
    assert emptied.json()["tts"] == {"source": "saved", "editable": True, "backends": []} or \
        emptied.json()["tts"]["source"] == "none"
    assert not any(k.startswith(VARIABLE) for k in env())


@pytest.mark.asyncio
@pytest.mark.parametrize("body, code", [
    ([], "invalid_body"),
    ({"half": "tts"}, "invalid_body"),
    ({"half": "both", "backends": []}, "bad_half"),
    ({"half": "tts", "backends": [], "extra": 1}, "unknown_field"),
    ({"half": "tts", "backends": [{"preset": "oara_voice", "api_key_env": "X"}]}, "unknown_field"),
    ({"half": "tts", "backends": [{"preset": "nope"}]}, "bad_preset"),
    ({"half": "tts", "backends": [{}]}, "bad_preset"),
    ({"half": "tts", "backends": [{"id": "tts7"}]}, "unknown_backend"),
    ({"half": "tts", "backends": [{"id": "../../env"}]}, "unknown_backend"),
    ({"half": "tts", "backends": [{"preset": "oara_voice"}] * 5}, "too_many"),
    ({"half": "tts", "backends": [{"preset": "oara_voice", "voice": "bad voice"}]}, "bad_voice"),
    ({"half": "tts", "backends": [{"preset": "oara_voice", "model": "x" * 65}]}, "bad_model"),
    ({"half": "tts", "backends": [{"preset": "oara_voice", "allow_remote": "yes"}]}, "invalid_body"),
    ({"half": "tts", "backends": [{"preset": "oara_voice", "clear_key": False}]}, "invalid_body"),
    ({"half": "tts", "backends": ["oara_voice"]}, "invalid_body"),
])
async def test_bad_bodies(world, body, code):
    async with world.client() as c:
        resp = await c.put("/api/speech/backends", json=body)
    assert resp.status_code == 400 and resp.json()["error"] == code, resp.text


@pytest.mark.asyncio
async def test_more_refusals(world):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice"}])
        twice = await put(c, "tts", [{"id": "tts1"}, {"id": "tts1"}])
        preset = await put(c, "tts", [{"id": "tts1", "preset": "openai_compatible"}])
        big = await c.put("/api/speech/backends", content=b"{" + b" " * 20000 + b"}")
        broken = await c.put("/api/speech/backends", content=b"{not json")
    assert twice.json()["error"] == "duplicate_backend"
    assert preset.status_code == 409 and preset.json()["error"] == "preset_change"
    assert big.status_code == 413 and broken.json()["error"] == "invalid_body"


@pytest.mark.asyncio
async def test_no_config_file(world):
    world.app.state.config_path = None
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
    assert resp.status_code == 409 and resp.json()["error"] == "no_config_file"
    assert not any(k.startswith(VARIABLE) for k in env())


@pytest.mark.asyncio
async def test_a_failed_config_write_puts_the_env_file_back(world, monkeypatch, tmp_path):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
        before_env, before_yaml = (tmp_path / "prom-env").read_text(), world.path.read_text()
        from prometheus.web import network

        def fail(target, updated):
            raise network.PersistError("disk full")

        monkeypatch.setattr(network, "replace_config", fail)
        resp = await put(c, "tts", [{"id": "tts1", "api_key": KEY2},
                                    {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
    assert resp.status_code == 500 and resp.json()["error"] == "save_failed"
    assert (tmp_path / "prom-env").read_text() == before_env and world.path.read_text() == before_yaml
    assert os.environ.get(f"{VARIABLE}TTS1") in (None, KEY) and f"{VARIABLE}TTS2" not in os.environ


@pytest.mark.asyncio
async def test_a_hand_written_block_is_not_mangled(tmp_path, net, resolve):
    world = World(tmp_path)
    world.path.write_text(world.path.read_text().replace(
        "    allow_remote: false\n", "    allow_remote: false\n  backends:\n    tts:\n      - id: tts1\n"
        "        preset: oara_voice\n        url: http://127.0.0.1:8015\n"))
    before = world.path.read_text()
    async with world.client() as c:
        resp = await put(c, "tts", [])
    assert resp.status_code == 500 and resp.json()["error"] == "save_failed"
    assert world.path.read_text() == before


# --------------------------------------------------------------------------- the fallback order


@pytest.mark.asyncio
async def test_the_next_backend_serves_when_the_first_is_down(world, net):
    net.box.down = True
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
        await put(c, "stt", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "whisper-1", "api_key": KEY2}])
        lines = await speak_lines(c)
        status = (await c.get("/api/speech")).json()
        heard = await c.post("/api/speech/transcribe", content=wav_of("hi"), headers={"content-type": "audio/wav"})
        view = (await c.get("/api/speech/backends")).json()
    assert lines[0]["backend"] == "tts2" and lines[0]["fallback"] is True and lines[-1]["reason"] == "complete"
    assert status["tts"]["backend"] == "tts2" and status["tts"]["fallback"] is True
    assert heard.json() == {"text": "hello from the box", "backend": "stt2", "fallback": True}
    assert [r["active"] for r in view["tts"]["backends"]] == [False, True]
    assert view["tts"]["backends"][0]["state"] == "down" and view["tts"]["backends"][0]["reason"] == "unreachable"
    assert [r.headers["authorization"] for r in net.box2.requests if r.url.path.startswith("/v1/audio")] == \
        [f"Bearer {KEY2}"] * 2


class FailsAfterOne(FakeVoiceBox):
    def _speech(self, request):
        if self.spoken:
            self.down = True
            raise httpx.ConnectError("gone", request=request)
        return super()._speech(request)


@pytest.mark.asyncio
async def test_a_stream_never_switches_backend_mid_reply(world, net):
    net.box = FailsAfterOne(key=KEY)
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
        lines = await speak_lines(c, "First sentence here. Second sentence here. Third one.")
    assert lines[0]["backend"] == "tts1"
    assert lines[-1]["reason"] == "unavailable" and lines[-1]["voice"] == "unreachable"
    assert net.box2.requests == []


@pytest.mark.asyncio
async def test_a_rejected_request_does_not_move_down_the_list(world, net):
    net.box.status["/v1/audio/speech"] = (400, b'{"detail": "unknown voice"}')
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
        first = await speak_lines(c)
        second = await speak_lines(c)
    assert first[-1]["voice"] == second[-1]["voice"] == "rejected"
    assert second[0]["backend"] == "tts1" and not [r for r in net.box2.requests if r.url.path.startswith("/v1/a")]


# --------------------------------------------------------------------------- the test route


@pytest.mark.asyncio
async def test_testing_a_backend(world, net):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "elevenlabs", "voice": VOICE_ID, "allow_remote": True, "api_key": "wrong"}])
        await put(c, "stt", [{"preset": "openai_compatible", "url": BOX2, "model": "whisper-1", "api_key": KEY2}])
        ok = (await c.post("/api/speech/backends/tts1/test")).json()
        refused = (await c.post("/api/speech/backends/tts2/test")).json()
        heard = (await c.post("/api/speech/backends/stt1/test")).json()
        unknown = await c.post("/api/speech/backends/tts9/test")
        view = (await c.get("/api/speech/backends")).json()
        net.eleven.status = 400
        await put(c, "tts", [{"id": "tts1"}, {"id": "tts2", "api_key": XI_KEY}])
        rejected = await c.post("/api/speech/backends/tts2/test")
    assert ok["ok"] is True and ok["state"] == "ok" and isinstance(ok["ms"], int) and "message" not in ok
    assert refused == {"id": "tts2", "ok": False, "state": "refused", "message": "The voice server refused its key.",
                       "ms": refused["ms"]}
    assert heard["ok"] is True
    sent = [r for r in net.box2.requests if r.url.path == "/v1/audio/transcriptions"]
    assert sent and b"RIFF" in sent[0].content
    assert unknown.status_code == 404 and unknown.json()["error"] == "unknown_backend"
    assert view["tts"]["backends"][1]["state"] == "down" and view["tts"]["backends"][1]["reason"] == "refused"
    assert view["tts"]["backends"][0]["state"] == "ok"
    assert rejected.json()["state"] == "rejected"
    _clean(rejected.text)


@pytest.mark.asyncio
async def test_the_cloud_is_checked_without_its_key(world, net):
    async with world.client() as c:
        await put(c, "tts", [{"preset": "elevenlabs", "voice": VOICE_ID, "allow_remote": True, "api_key": XI_KEY}])
        status = (await c.get("/api/speech")).json()
    assert status["tts"]["state"] == "ok"
    assert [(r.method, r.url.path) for r in net.eleven.requests] == [("GET", "/")]
    assert "xi-api-key" not in net.eleven.requests[0].headers


# --------------------------------------------------------------------------- the daemon's other voice surfaces


def test_other_surfaces_use_the_first_saved_openai_backend(tmp_path):
    cfg = {"speech": {"backends": {
        "tts": [{"id": "tts1", "preset": "elevenlabs", "url": "https://api.elevenlabs.io", "voice": VOICE_ID,
                 "allow_remote": True},
                {"id": "tts2", "preset": "openai_compatible", "url": BOX2, "model": "tts-1"}],
        "stt": [{"id": "stt1", "preset": "elevenlabs", "url": "https://api.elevenlabs.io", "voice": VOICE_ID,
                 "allow_remote": True}]}}}
    tts = voice_remote.remote_settings("tts", cfg)
    assert tts is not None and tts.backend_id == "tts2" and tts.url == BOX2 + "/v1/audio/speech"
    assert tts.api_key_env == f"{VARIABLE}TTS2" and tts.wire == "openai"
    assert voice_remote.remote_settings("stt", cfg) is None  # a saved list that offers nothing usable: not a piece
    only_cloud = {"speech": {"backends": {"tts": [cfg["speech"]["backends"]["tts"][0]]}}}
    assert voice_remote.remote_settings("tts", only_cloud) is None


def test_a_hand_edit_the_address_rules_refuse_is_not_used(caplog):
    cfg = {"speech": {"backends": {"tts": [
        {"id": "tts1", "preset": "openai_compatible", "url": "http://10.0.0.5:8000", "model": "tts-1"},
        {"id": "tts1", "preset": "oara_voice", "url": BOX},
        {"id": "tts2", "preset": "oara_voice", "url": "http://u:p@127.0.0.1:1"},
        {"id": "tts3", "preset": "oara_voice", "url": BOX}]}}}
    found = backends_mod.candidates("tts", cfg)
    assert [s.backend_id for s in found] == ["tts3"]
    assert voice_remote.remote_settings("tts", cfg).backend_id == "tts3"


# --------------------------------------------------------------------------- the floor


def test_the_keys_are_kept_in_the_floored_credentials_folder(monkeypatch, tmp_path):
    """The keys go to the env file the daemon resolves; by default that is in ~/.config/prometheus, the folder
    tests/test_credentials_folder_floor.py proves is out of reach of the agent's shell and file tools."""
    from prometheus.config.env_file import get_env_file_path

    monkeypatch.delenv("PROMETHEUS_ENV_FILE", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert get_env_file_path() == tmp_path / ".config" / "prometheus" / "env"


def test_a_variable_is_named_by_the_daemon_only():
    assert backends_mod.key_env("tts2") == f"{VARIABLE}TTS2"
    assert backends_mod.key_env("stt9999") == f"{VARIABLE}STT9999"
    for bad in ("tts0", "tts01", "tts10000", "TTS1", "stt1\n", "../x", "api", ""):
        with pytest.raises(ValueError):
            backends_mod.key_env(bad)


# --------------------------------------------------------------------------- review fixes


@pytest.mark.asyncio
async def test_a_stream_bound_to_a_backend_never_carries_the_key_for_its_new_address(world, net):
    """Review 1, M1: a stream keeps its backend; the backend's new address is a new id, so the new key is under a
    variable the open stream never reads."""
    import asyncio

    async with world.client() as c:
        await put(c, "tts", [{"preset": "openai_compatible", "url": BOX, "model": "tts-1", "api_key": KEY}])
        settings = await world.app.state.speech.voice.ready("tts")
        bound = world.app.state.speech.voice.bound(settings)
        await bound.synthesize("one")
        moved = await put(c, "tts", [{"id": "tts1", "url": BOX2, "api_key": KEY2}])
        assert moved.status_code == 200
        with pytest.raises(voice_mod.VoiceUnavailable):
            await bound.synthesize("two")  # the old variable is gone: no key at all goes to the old address
        await asyncio.sleep(0)
    keys = [r.headers.get("authorization") for r in net.box.requests if r.url.path == "/v1/audio/speech"]
    assert keys == [f"Bearer {KEY}", None]


def test_saved_backends_never_go_through_a_proxy(monkeypatch):
    """Review 1, M2: Telegram and the tools' client ignores proxy variables for a saved backend's key."""
    import asyncio

    seen: list[bool] = []

    class Spy(httpx.AsyncClient):
        def __init__(self, *a, trust_env=True, **kw):
            seen.append(trust_env)
            super().__init__(*a, transport=httpx.MockTransport(lambda r: httpx.Response(200, content=wav_of("x"))),
                             **kw)

    monkeypatch.setattr(voice_remote.httpx, "AsyncClient", Spy)
    saved = voice_remote.RemoteVoice(kind="tts", url=BOX + "/v1/audio/speech", api_key_env=f"{VARIABLE}TTS1",
                                     model="tts-1", voice="", timeout_seconds=5, backend_id="tts1")
    shipped = voice_remote.RemoteVoice(kind="tts", url=BOX + "/v1/audio/speech", api_key_env="X_KEY",
                                       model="tts-1", voice="", timeout_seconds=5)
    out = Path(os.environ.get("TMPDIR", "/tmp"))
    for settings in (saved, shipped):
        asyncio.run(voice_remote.synthesize_remote(settings, "hi", out / f"spy-{secrets.token_hex(4)}.wav"))
    assert seen == [False, True]


@pytest.mark.asyncio
async def test_the_read_only_rows_are_tested_per_half(tmp_path, net, resolve):
    """Review 1, L1: config (and piece) is in both halves, so the test takes ?half=."""
    world = World(tmp_path, f"stt:\n  url: \"{BOX2}\"\n  api_key_env: SPEECH_TEST_KEY2\n"
                            f"tts:\n  url: \"{BOX}\"\n  api_key_env: SPEECH_TEST_KEY\n")
    with open(tmp_path / "prom-env", "a") as fh:
        fh.write(f"SPEECH_TEST_KEY={KEY}\nSPEECH_TEST_KEY2={KEY2}\n")
    async with world.client() as c:
        ambiguous = await c.post("/api/speech/backends/config/test")
        stt = await c.post("/api/speech/backends/config/test", params={"half": "stt"})
    assert ambiguous.status_code == 400 and ambiguous.json()["error"] == "bad_half"
    assert stt.json()["ok"] is True
    assert [r.url.path for r in net.box2.requests if r.method == "POST"] == ["/v1/audio/transcriptions"]


@pytest.mark.asyncio
async def test_an_odd_value_in_the_other_half_is_a_named_refusal(tmp_path, net, resolve):
    """Review 1, L2: a YAML date in the other half's list cannot be written back as JSON."""
    world = World(tmp_path)
    world.path.write_text(world.path.read_text().replace(
        "    allow_remote: false\n",
        '    allow_remote: false\n  backends: {"tts": [{"id": "tts1", "preset": "oara_voice", '
        '"url": "http://127.0.0.1:8015", "when": 2024-01-01}]}\n'))
    async with world.client() as c:
        resp = await put(c, "stt", [{"preset": "oara_voice"}])
    assert resp.status_code == 500 and resp.json()["error"] == "save_failed"


@pytest.mark.asyncio
async def test_the_key_of_an_entry_left_out_on_reading_goes_with_the_list(tmp_path, net, resolve):
    """Review 1, L4."""
    world = World(tmp_path)
    world.path.write_text(world.path.read_text().replace(
        "    allow_remote: false\n",
        '    allow_remote: false\n  backends: {"tts": [{"id": "tts4", "preset": "nope"}]}\n'))
    with open(tmp_path / "prom-env", "a") as fh:
        fh.write(f"{VARIABLE}TTS4={KEY}\n")
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice"}])
    assert resp.status_code == 200 and resp.json()["tts"]["backends"][0]["id"] == "tts5"
    assert not any(k.startswith(VARIABLE) for k in env())


# --------------------------------------------------------------------------- review 2 fixes


@pytest.mark.asyncio
async def test_a_key_a_server_echoes_back_never_reaches_a_log_line(world, net, caplog):
    """Review 2, M1: a server that puts the key in its error body (as the fake ElevenLabs does) is quoted without it."""
    net.eleven.status = 400
    async with world.client() as c:
        await put(c, "tts", [{"preset": "elevenlabs", "voice": VOICE_ID, "allow_remote": True, "api_key": XI_KEY}])
        resp = await c.post("/api/speech/backends/tts1/test")
    assert resp.json()["state"] == "rejected"
    lines = [r.getMessage() for r in caplog.get_records("call")]
    assert any("<key>" in line for line in lines), lines
    assert not any(XI_KEY in line or XI_KEY[:12] in line for line in lines)


def test_a_cut_key_is_not_left_half_written():
    settings = voice_remote.RemoteVoice(kind="tts", url=BOX, api_key_env="SPEECH_ECHO_KEY", model="m", voice="",
                                        timeout_seconds=5)
    os.environ["SPEECH_ECHO_KEY"] = KEY
    try:
        words = settings.server_words("x" * 195 + KEY + " tail")  # the key straddles the 200-character cut
    finally:
        os.environ.pop("SPEECH_ECHO_KEY")
    assert KEY[:5] not in words and words == "x" * 195 + "<key>"


@pytest.mark.asyncio
async def test_a_change_never_writes_over_another_writers_edit(world, monkeypatch):
    """Review 2, L3: the file changed between planning and writing (PUT /api/model, a hand edit): refused, nothing
    written, the other edit kept."""
    from prometheus.speech import backend_changes

    real = backend_changes.plan

    def plan_then_edit(body, path):
        change = real(body, path)
        Path(path).write_text(Path(path).read_text() + "# someone else's edit\n")
        return change

    monkeypatch.setattr(backend_changes, "plan", plan_then_edit)
    async with world.client() as c:
        resp = await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY}])
    assert resp.status_code == 409 and resp.json()["error"] == "config_changed"
    assert "# someone else's edit" in world.path.read_text() and "  backends:" not in world.path.read_text()
    assert not any(k.startswith(VARIABLE) for k in env())


@pytest.mark.asyncio
async def test_active_names_the_backend_the_next_request_starts_on(world, net):
    """Review 2, L2: a key refused by a call is skipped for 30 s, then tried again; active says the same."""
    async with world.client() as c:
        await put(c, "tts", [{"preset": "oara_voice", "api_key": KEY},
                             {"preset": "openai_compatible", "url": BOX2, "model": "tts-1", "api_key": KEY2}])
        net.box.status["/v1/audio/speech"] = (401, b"")  # a key refused on the audio route only: a check passes
        voice = world.app.state.speech.voice
        first = (await voice.ready("tts")).backend_id
        with pytest.raises(voice_mod.VoiceUnavailable):
            await voice.synthesize("hi", await voice.ready("tts"))
        after = (await voice.ready("tts")).backend_id
        view = (await c.get("/api/speech/backends")).json()
        h = voice._health(voice.candidates("tts")[0])
        h.failed_at -= voice_mod.CHECK_TTL + 1  # 30 s on
        later_ready = (await voice.ready("tts")).backend_id
        later_view = (await c.get("/api/speech/backends")).json()
    assert first == "tts1" and after == "tts2"
    assert [r["active"] for r in view["tts"]["backends"]] == [False, True]
    assert later_ready == "tts1"
    assert [r["active"] for r in later_view["tts"]["backends"]] == [True, False]


def test_doctor_never_names_a_saved_backends_variable(monkeypatch):
    """Review 2, L1."""
    from prometheus.cli import doctor
    from prometheus.infra import voice_remote as vr

    cfg = {"speech": {"backends": {"tts": [{"id": "tts3", "preset": "oara_voice", "url": BOX}]}}}
    for answer in (("refused", 401), ("unreachable", None)):
        monkeypatch.setattr(vr, "probe", lambda settings, timeout=5.0, a=answer: a)
        rows = doctor.check_voice_remotes(cfg)
        text = " ".join(f"{r.message} {r.fix}" for r in rows)
        assert rows and VARIABLE not in text and "tts3" in text and "tts.url" not in text
