"""The voice settings routes (speech/settings.py, web/speech_settings_routes.py), on the real app.

Real throughout: ``create_app``, the bearer middleware and its device tokens, ``route_access``. The one stand-in is
the voice box: :class:`SettingsBox` adds the settings surface of the voice box's contract (``GET``/``PUT
/v1/settings``, ``GET /v1/voices``, as the OAra voice plugin serves them) to the speech route's fake box.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path

import httpx
import pytest

pytest.importorskip("fastapi")

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.engine.session import SessionManager  # noqa: E402
from prometheus.speech import settings as settings_mod  # noqa: E402
from prometheus.speech import voice as voice_mod  # noqa: E402
from prometheus.web import route_access  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402
from tests.support.fake_voice_box import FakeVoiceBox  # noqa: E402

GLOBAL = "settings-global-" + secrets.token_hex(8)
KEY_ENV = "PROMETHEUS_SPEECH_SETTINGS_KEY"
KEY = "speech-settings-key-" + secrets.token_hex(6)
BOX = "http://127.0.0.1:8015"
ROUTES = {("GET", "/api/speech/settings"), ("PUT", "/api/speech/settings")}


class SettingsBox(FakeVoiceBox):
    """The voice box with its runtime settings surface, from the plugin's own contract."""

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.held = {"voice": "af_heart", "speed": 1.0, "engine": "kokoro", "silence_gate_rms": 32.0,
                     "vad_sensitivity": 0.5}
        self.model = "large-v3-turbo"
        self.voices = ["af_heart", "af_bella", "am_adam"]
        self.running = {"kokoro"}
        self.puts: list[dict] = []
        self.warn = False
        self.voices_down = False

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path in ("/v1/settings", "/v1/voices") and not self.down and path not in self.status:
            self.requests.append(request)
            if self.key and request.headers.get("authorization") != f"Bearer {self.key}":
                return httpx.Response(401, json={"detail": "missing or invalid bearer token (OARA_API_TOKEN)"})
            if path == "/v1/voices":
                if self.voices_down:
                    return httpx.Response(502, json={"error": "tts unavailable: cannot list voices"})
                return httpx.Response(200, json={"engine": self.held["engine"], "active": self.held["voice"],
                                                 "voices": self.voices})
            if request.method == "GET":
                return httpx.Response(200, json=self._settings())
            return self._put(json.loads(request.content))
        return super().handler(request)

    def _settings(self) -> dict:
        return {
            "stt": {"model": self.model, "tier": "gpu", "silence_gate_rms": self.held["silence_gate_rms"]},
            "tts": {"engine": self.held["engine"], "voice": self.held["voice"], "speed": self.held["speed"],
                    "engines": [{"id": e, "available": e in self.running, "active": e == self.held["engine"]}
                                | ({} if e in self.running else {"reason": "server not answering"})
                                for e in ("kokoro", "chatterbox", "system")]},
            "vad": {"sensitivity": self.held["vad_sensitivity"], "health": "ok"},
            "ranges": {"speed": [0.5, 2.0], "vad_sensitivity": [0.1, 0.9], "silence_gate_rms": [0.0, 1000.0]},
        }

    def _put(self, body: dict) -> httpx.Response:
        self.puts.append(body)
        if "stt_model" in body:
            return httpx.Response(409, json={"error": "model_change", "detail": "fixed by the whisper server"})
        if "engine" in body and body["engine"] not in self.running:
            return httpx.Response(409, json={"error": "engine_not_running",
                                             "detail": f"{body['engine']} at http://10.1.2.3:8020 is not running"})
        if "voice" in body and body["voice"] not in self.voices:
            return httpx.Response(400, json={"error": "unknown_voice", "detail": f"voice {body['voice']!r} at {BOX}"})
        self.held.update(body)
        answer = self._settings() | {"changed": sorted(body)}
        if self.warn:
            answer["warnings"] = [f"the TTS server did not take the new voice/speed (http://10.1.2.3:8020 {KEY})"]
        return httpx.Response(200, json=answer)


def _config(url: str = BOX, **extra) -> dict:
    cfg: dict = {"web": {"api_token": GLOBAL}, "stt": {"url": url, "api_key_env": KEY_ENV},
                 "tts": {"url": url, "api_key_env": KEY_ENV}}
    cfg.update(extra)
    return cfg


class World:
    def __init__(self, tmp_path: Path, config: dict) -> None:
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.app = create_app(config, session_mgr=SessionManager(), device_store=self.devices)
        self.phone = self.devices.mint("phone", "ios")
        self.owner = self.devices.mint_owner("owner-mac", "macos", by="test")

    def client(self, who: str) -> httpx.AsyncClient:
        token = {"op": GLOBAL, "phone": self.phone["token"], "owner": self.owner["token"]}[who]
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://test",
                                 headers={"Authorization": f"Bearer {token}"}, timeout=10)


@pytest.fixture(autouse=True)
def _key(tmp_path, monkeypatch):
    monkeypatch.delenv(KEY_ENV, raising=False)
    Path(tmp_path / "prom-env").write_text(f"{KEY_ENV}={KEY}\n")


@pytest.fixture
def box(monkeypatch):
    fake = SettingsBox(key=KEY)
    real = httpx.AsyncClient
    monkeypatch.setattr(voice_mod, "_client",
                        lambda timeout: real(transport=httpx.MockTransport(fake.handler), timeout=timeout))
    return fake


@pytest.fixture
def world(tmp_path, box):
    return World(tmp_path, _config())


def _no_secrets(resp: httpx.Response) -> None:
    text = resp.text
    for secret in (KEY, KEY_ENV, "OARA_API_TOKEN", "127.0.0.1", "8015", "10.1.2.3", "http://"):
        assert secret not in text, f"{secret!r} leaked into {text}"


# --------------------------------------------------------------------------- access


def test_the_routes_are_the_owners_only():
    assert ROUTES <= route_access.OPERATOR_ONLY
    assert not ROUTES & route_access.SCOPED_ALLOWED
    for method, path in ROUTES:
        assert not route_access.is_scoped_allowed(method, path)


@pytest.mark.asyncio
async def test_a_chat_only_phone_is_refused_and_the_box_hears_nothing(world, box):
    async with world.client("phone") as c:
        read = await c.get("/api/speech/settings")
        write = await c.put("/api/speech/settings", json={"voice": "af_bella"})
    assert read.status_code == write.status_code == 403
    assert read.json()["error"] == "operator_only"
    assert box.requests == [] and box.held["voice"] == "af_heart"


@pytest.mark.asyncio
async def test_no_token_is_refused(world, box):
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=world.app), base_url="http://test") as c:
        assert (await c.get("/api/speech/settings")).status_code == 401
        assert (await c.put("/api/speech/settings", json={"speed": 1.25})).status_code == 401
    assert box.requests == []


# --------------------------------------------------------------------------- read


@pytest.mark.asyncio
@pytest.mark.parametrize("who", ["op", "owner"])
async def test_read(world, box, who):
    async with world.client(who) as c:
        resp = await c.get("/api/speech/settings")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    assert resp.json() == {
        "version": 1,
        "current": {"stt_model": "large-v3-turbo", "tts_engine": "kokoro", "voice": "af_heart", "speed": 1.0,
                    "silence_threshold": 0.5, "silence_gate_rms": 32.0},
        "options": {"stt_models": ["large-v3-turbo"], "tts_engines": ["kokoro"],
                    "voices": ["af_heart", "af_bella", "am_adam"], "speed": {"min": 0.5, "max": 2.0},
                    "silence_threshold": {"min": 0.1, "max": 0.9}, "silence_gate_rms": {"min": 0.0, "max": 1000.0}},
        "fixed": ["stt_model"],
    }
    _no_secrets(resp)
    sent = [r for r in box.requests if r.url.path == "/v1/settings"]
    assert sent and sent[0].headers["authorization"] == f"Bearer {KEY}"


@pytest.mark.asyncio
async def test_a_running_second_engine_is_offered(world, box):
    box.running.add("chatterbox")
    async with world.client("owner") as c:
        options = (await c.get("/api/speech/settings")).json()["options"]
    assert options["tts_engines"] == ["kokoro", "chatterbox"]


@pytest.mark.asyncio
async def test_the_box_is_checked_before_it_is_passed_on(world, box):
    box.voices = ["af_heart", "bad voice", "<script>", 7, "x" * 80, "am_adam"]
    box.model = "http://10.1.2.3:9000/whisper"
    async with world.client("owner") as c:
        resp = await c.get("/api/speech/settings")
    body = resp.json()
    assert body["options"]["voices"] == ["af_heart", "am_adam"]
    assert body["current"]["stt_model"] is None and body["options"]["stt_models"] == []
    _no_secrets(resp)


@pytest.mark.asyncio
async def test_no_voice_list_still_reads(world, box):
    box.voices_down = True
    async with world.client("owner") as c:
        body = (await c.get("/api/speech/settings")).json()
    assert body["current"]["voice"] == "af_heart" and body["options"]["voices"] == []


# --------------------------------------------------------------------------- change


@pytest.mark.asyncio
@pytest.mark.parametrize("field, value, box_field", [
    ("voice", "af_bella", "voice"),
    ("speed", 1.25, "speed"),
    ("silence_threshold", 0.7, "vad_sensitivity"),
    ("silence_gate_rms", 48.0, "silence_gate_rms"),
    ("silence_gate_rms", 0, "silence_gate_rms"),
])
async def test_a_change_reaches_the_box_and_sticks(world, box, field, value, box_field):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={field: value})
        again = await c.get("/api/speech/settings")
    assert resp.status_code == 200, resp.text
    assert box.puts == [{box_field: value}]
    assert resp.json()["current"][field] == value and resp.json()["changed"] == [field]
    assert again.json()["current"][field] == value
    _no_secrets(resp)


@pytest.mark.asyncio
async def test_an_engine_switch(world, box):
    box.running.add("chatterbox")
    async with world.client("op") as c:
        resp = await c.put("/api/speech/settings", json={"tts_engine": "chatterbox"})
    assert resp.status_code == 200 and box.puts == [{"engine": "chatterbox"}]
    assert resp.json()["current"]["tts_engine"] == "chatterbox"


@pytest.mark.asyncio
async def test_an_unchanged_value_is_not_sent(world, box):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"voice": "af_heart", "stt_model": "large-v3-turbo"})
    assert resp.status_code == 200 and resp.json()["changed"] == []
    assert box.puts == []


@pytest.mark.asyncio
async def test_the_stt_model_is_fixed(world, box):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"stt_model": "small"})
    assert resp.status_code == 409 and resp.json()["error"] == "stt_model_fixed"
    assert box.puts == []


@pytest.mark.asyncio
@pytest.mark.parametrize("change, status, error", [
    ({"tts_engine": "chatterbox"}, 409, "engine_not_running"),
    ({"voice": "zz_nobody"}, 400, "unknown_voice"),
])
async def test_the_boxs_refusal_is_named_in_our_words(world, box, change, status, error):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json=change)
    assert resp.status_code == status and resp.json()["error"] == error
    _no_secrets(resp)
    assert box.held["voice"] == "af_heart" and box.held["engine"] == "kokoro"


@pytest.mark.asyncio
async def test_the_boxs_warnings_are_never_passed_on_verbatim(world, box):
    box.warn = True
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"speed": 1.5})
    assert resp.status_code == 200 and len(resp.json()["warnings"]) == 1
    _no_secrets(resp)


@pytest.mark.asyncio
@pytest.mark.parametrize("body, error", [
    ([], "invalid_body"),
    ("voice", "invalid_body"),
    ({}, "invalid_body"),
    ({"volume": 3}, "unknown_field"),
    ({"stt_model": "small", "vad_sensitivity": 0.5}, "unknown_field"),
    ({"voice": ""}, "bad_voice"),
    ({"voice": "af heart"}, "bad_voice"),
    ({"voice": "../etc"}, "bad_voice"),
    ({"voice": "a" * 65}, "bad_voice"),
    ({"voice": 3}, "bad_voice"),
    ({"tts_engine": None}, "bad_tts_engine"),
    ({"speed": True}, "bad_speed"),
    ({"speed": "1.0"}, "bad_speed"),
    ({"speed": 0.25}, "bad_speed"),
    ({"speed": 2.5}, "bad_speed"),
    ({"silence_threshold": 0.95}, "bad_silence_threshold"),
    ({"silence_threshold": 0}, "bad_silence_threshold"),
    ({"silence_gate_rms": -1}, "bad_silence_gate_rms"),
    ({"silence_gate_rms": 1000.5}, "bad_silence_gate_rms"),
    ({"silence_gate_rms": "32"}, "bad_silence_gate_rms"),
    ({"silence_gate_rms": False}, "bad_silence_gate_rms"),
])
async def test_a_bad_change_never_reaches_the_box(world, box, body, error):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json=body)
    assert resp.status_code == 400 and resp.json()["error"] == error
    assert box.requests == []


@pytest.mark.asyncio
async def test_not_json_and_too_large(world, box):
    async with world.client("owner") as c:
        bad = await c.put("/api/speech/settings", content=b"{nope", headers={"content-type": "application/json"})
        nan = await c.put("/api/speech/settings", content=b'{"speed": NaN}',
                          headers={"content-type": "application/json"})
        big = await c.put("/api/speech/settings", json={"voice": "a" * (settings_mod.BODY_CAP + 1)})
    assert bad.status_code == 400 and bad.json()["error"] == "invalid_body"
    assert nan.status_code == 400 and nan.json()["error"] == "bad_speed"
    assert big.status_code == 413
    assert box.requests == []


# --------------------------------------------------------------------------- tts.voice pinned


@pytest.mark.asyncio
async def test_a_voice_pinned_in_prometheus_yaml(tmp_path, box):
    cfg = _config()
    cfg["tts"]["voice"] = "am_adam"
    world = World(tmp_path, cfg)
    async with world.client("owner") as c:
        body = (await c.get("/api/speech/settings")).json()
        resp = await c.put("/api/speech/settings", json={"voice": "af_bella"})
        speed = await c.put("/api/speech/settings", json={"speed": 0.75})
    assert body["current"]["voice"] == "am_adam" and body["options"]["voices"] == ["am_adam"]
    assert "voice" in body["fixed"]
    assert resp.status_code == 409 and resp.json()["error"] == "voice_pinned"
    assert speed.status_code == 200 and box.puts == [{"speed": 0.75}]


# --------------------------------------------------------------------------- the box


@pytest.mark.asyncio
async def test_a_box_on_another_computer_is_refused_by_default(tmp_path, box):
    world = World(tmp_path, _config("http://192.0.2.10:8015"))
    async with world.client("owner") as c:
        read = await c.get("/api/speech/settings")
        write = await c.put("/api/speech/settings", json={"speed": 1.25})
    assert read.status_code == write.status_code == 403
    assert read.json()["error"] == "remote_box"
    assert box.requests == []
    assert "192.0.2" not in read.text


@pytest.mark.asyncio
async def test_a_remote_box_when_the_owner_allows_it(tmp_path, box):
    world = World(tmp_path, _config("http://192.0.2.10:8015", speech={"settings": {"allow_remote": True}}))
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"speed": 1.25})
    assert resp.status_code == 200 and box.puts == [{"speed": 1.25}]
    assert all(r.url.host == "192.0.2.10" for r in box.requests)


@pytest.mark.asyncio
async def test_allow_remote_must_be_true_itself(tmp_path, box):
    world = World(tmp_path, _config("http://192.0.2.10:8015", speech={"settings": {"allow_remote": "yes"}}))
    async with world.client("owner") as c:
        assert (await c.get("/api/speech/settings")).status_code == 403


@pytest.mark.asyncio
async def test_nothing_configured(tmp_path, box):
    world = World(tmp_path, {"web": {"api_token": GLOBAL}})
    async with world.client("owner") as c:
        resp = await c.get("/api/speech/settings")
    assert resp.status_code == 503 and resp.json()["voice"] == "not_configured"


@pytest.mark.asyncio
async def test_the_box_down(world, box):
    box.down = True
    async with world.client("owner") as c:
        read = await c.get("/api/speech/settings")
        write = await c.put("/api/speech/settings", json={"speed": 1.25})
    assert read.status_code == write.status_code == 503
    assert read.json() == {"error": "speech_unavailable", "voice": "unreachable",
                           "message": "The voice server isn't answering."}
    _no_secrets(read)


@pytest.mark.asyncio
async def test_a_refused_key(world, box):
    box.key = "another-key"
    async with world.client("owner") as c:
        resp = await c.get("/api/speech/settings")
    assert resp.status_code == 503 and resp.json()["voice"] == "refused"
    _no_secrets(resp)


@pytest.mark.asyncio
async def test_a_box_without_a_settings_api(world, box):
    box.status["/v1/settings"] = (404, b'{"detail": "not found"}')
    async with world.client("owner") as c:
        resp = await c.get("/api/speech/settings")
    assert resp.status_code == 501 and resp.json()["error"] == "settings_not_supported"


@pytest.mark.asyncio
async def test_an_oversized_answer_is_refused(world, box):
    box.status["/v1/settings"] = (200, b"[" + b"0," * settings_mod.MAX_ANSWER_BYTES + b"0]")
    async with world.client("owner") as c:
        resp = await c.get("/api/speech/settings")
    assert resp.status_code == 503 and resp.json()["voice"] == "failed"


@pytest.mark.asyncio
async def test_a_preview_speaks_with_what_the_box_holds(world, box):
    """The preview is POST /api/speech/speak: it sends no voice of its own, so the box's new voice is the one heard."""
    async with world.client("owner") as c:
        assert (await c.put("/api/speech/settings", json={"voice": "af_bella"})).status_code == 200
        resp = await c.post("/api/speech/speak", json={"text": "This is how I sound."})
    assert resp.status_code == 200
    spoken = [json.loads(r.content) for r in box.requests if r.url.path == "/v1/audio/speech"]
    assert spoken and all("voice" not in s for s in spoken)
    assert box.held["voice"] == "af_bella"


# --------------------------------------------------------------------------- the silence gate and the VAD threshold


@pytest.mark.asyncio
async def test_the_silence_gate_and_the_silence_threshold_are_separate_knobs(world, box):
    """The gate is the box's RMS level gate before speech-to-text; the threshold is its VAD speech probability."""
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"silence_gate_rms": 64.0, "silence_threshold": 0.6})
    assert resp.status_code == 200, resp.text
    assert box.puts == [{"silence_gate_rms": 64.0, "vad_sensitivity": 0.6}]
    assert box.held["silence_gate_rms"] == 64.0 and box.held["vad_sensitivity"] == 0.6
    assert resp.json()["changed"] == ["silence_gate_rms", "silence_threshold"]


@pytest.mark.asyncio
async def test_a_box_that_reports_no_gate_reads_as_none_with_the_default_range(world, box):
    real = box._settings

    def without_gate() -> dict:
        body = real()
        body["stt"].pop("silence_gate_rms")
        body["ranges"].pop("silence_gate_rms")
        return body

    box._settings = without_gate
    async with world.client("owner") as c:
        body = (await c.get("/api/speech/settings")).json()
    assert body["current"]["silence_gate_rms"] is None
    assert body["options"]["silence_gate_rms"] == {"min": 0.0, "max": 1000.0}


# --------------------------------------------------------------------------- audit


def _audit_rows() -> list:
    from prometheus.config.paths import get_data_dir
    from prometheus.permissions.audit import AuditLogger

    return AuditLogger(get_data_dir()).query_recent(tool_name="speech.settings")


@pytest.mark.asyncio
async def test_a_change_writes_an_allow_row_naming_the_caller_and_values(world, box):
    async with world.client("owner") as c:
        assert (await c.put("/api/speech/settings", json={"speed": 1.25})).status_code == 200
    rows = _audit_rows()
    assert len(rows) == 1
    assert rows[0].decision.value == "allow" and rows[0].user_id == world.owner["id"]
    assert "speed" in rows[0].tool_input_summary and "1.25" in rows[0].tool_input_summary
    assert KEY not in rows[0].tool_input_summary and KEY not in rows[0].reason


@pytest.mark.asyncio
async def test_the_global_token_is_named_in_the_row(world, box):
    async with world.client("op") as c:
        assert (await c.put("/api/speech/settings", json={"silence_gate_rms": 40.0})).status_code == 200
    assert [r.user_id for r in _audit_rows()] == ["global"]


@pytest.mark.asyncio
@pytest.mark.parametrize("body, code", [
    ({"voice": "zz_nobody"}, "unknown_voice"),
    ({"speed": 9.0}, "bad_speed"),
    ({"stt_model": "small"}, "stt_model_fixed"),
    ({"api_key": "sk-should-never-be-recorded"}, "unknown_field"),
])
async def test_a_refused_change_writes_a_deny_row_with_names_only(world, box, body, code):
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json=body)
    assert resp.json()["error"] == code
    rows = _audit_rows()
    assert len(rows) == 1 and rows[0].decision.value == "deny" and code in rows[0].reason
    for value in body.values():
        assert str(value) not in rows[0].tool_input_summary
    assert "api_key" not in rows[0].tool_input_summary


@pytest.mark.asyncio
async def test_a_box_failure_writes_a_deny_row(world, box):
    box.down = True
    async with world.client("owner") as c:
        assert (await c.put("/api/speech/settings", json={"speed": 1.25})).status_code == 503
    rows = _audit_rows()
    assert len(rows) == 1 and rows[0].decision.value == "deny" and "unreachable" in rows[0].reason


@pytest.mark.asyncio
async def test_no_change_and_reads_write_no_row(world, box):
    async with world.client("owner") as c:
        await c.get("/api/speech/settings")
        assert (await c.put("/api/speech/settings", json={"voice": "af_heart"})).json()["changed"] == []
    assert _audit_rows() == []


@pytest.mark.asyncio
async def test_a_broken_audit_sink_does_not_fail_the_change(world, box, monkeypatch):
    from prometheus.permissions import audit as audit_mod

    def broken(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(audit_mod.AuditLogger, "log", broken)
    async with world.client("owner") as c:
        resp = await c.put("/api/speech/settings", json={"speed": 1.5})
    assert resp.status_code == 200 and box.held["speed"] == 1.5
