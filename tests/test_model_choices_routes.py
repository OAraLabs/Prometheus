"""``POST``/``DELETE /api/models/{preset}/choices`` — the owner adds a model name to a cloud preset's picker list.

``POST /api/sessions/{id}/model`` takes only a name on the preset's vetted list, by design. These routes are how
the OWNER lengthens that list without hand-editing ``slash_commands.<preset>.models``. Pinned here:

* every code: ``unknown_preset`` 404, ``bad_model`` 400, ``backend_preset`` 409, ``no_config_file`` 409,
  ``persist_failed`` 500, ``is_default`` 409, ``not_listed`` 404, and ``operator_only`` 403 for a scoped device;
* the seeding: a user list REPLACES the built-ins, so the first add writes them too and the picker keeps them;
* a name already offered is a 200 that writes nothing;
* the round trip: the returned key is accepted by ``POST /api/sessions/{id}/model`` at once, and again after a
  restart (a fresh app booted from the saved file, and the boot-time restore of a stored choice);
* the file edit keeps every comment, and rewrites a block list in place.
"""

from __future__ import annotations

import secrets
from pathlib import Path

import pytest
import yaml

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from prometheus.config.device_store import DeviceStore  # noqa: E402
from prometheus.router.model_router import (  # noqa: E402
    PRESET_MODEL_CHOICES,
    ModelRouter,
    RouterConfig,
    resolve_model_choices,
    resolve_slash_command_target,
    restore_cloud_overrides,
)
from prometheus.web import model_choices as mc  # noqa: E402
from prometheus.web.server import create_app  # noqa: E402

TOKEN = "choices-test-" + secrets.token_hex(8)
_FAKE_KEY = "not" + "a" + "real" + "key"
NEW = "qwen5-preview"

FILE = """\
# Prometheus config. Comments are the reasoning; they must survive an edit.
model:
  provider: "llama_cpp"
  base_url: "http://127.0.0.1:8080"
  model: "local-model"   # the box's own

backends:
  4090:
    provider: llama_cpp
    base_url: http://gpu-box:8080

web:
  enabled: true   # the REST surface
"""


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("PROMETHEUS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("PROMETHEUS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("QWEN_API_KEY", _FAKE_KEY)


def _router() -> ModelRouter:
    return ModelRouter(RouterConfig(), primary_provider=object(), primary_adapter=object(),
                       primary_model="local-model")


class Daemon:
    """A config file on disk and the app that booted from it; ``boot()`` again is a restart."""

    def __init__(self, tmp_path: Path, text: str = FILE) -> None:
        self.path = tmp_path / "prometheus.yaml"
        self.path.write_text(text, encoding="utf-8")
        self.devices = DeviceStore(tmp_path / "devices.db")
        self.boot()

    def boot(self) -> None:
        self.config = yaml.safe_load(self.path.read_text(encoding="utf-8"))
        self.config.setdefault("web", {})["api_token"] = TOKEN
        self.router = _router()
        self.app = create_app(self.config, device_store=self.devices, model_router=self.router)
        self.app.state.config_path = str(self.path)
        self.client = TestClient(self.app, client=("127.0.0.1", 50123))

    def call(self, method: str, url: str, token: str = TOKEN, **kw):
        return self.client.request(method, url, headers={"Authorization": f"Bearer {token}"}, **kw)

    def add(self, preset: str, model, **kw):
        return self.call("POST", f"/api/models/{preset}/choices", json={"model": model}, **kw)

    def remove(self, preset: str, model: str, **kw):
        return self.call("DELETE", f"/api/models/{preset}/choices/{model}", **kw)

    def pick(self, session: str, key: str):
        return self.call("POST", f"/api/sessions/{session}/model", json={"key": key})

    @property
    def text(self) -> str:
        return self.path.read_text(encoding="utf-8")

    def saved_list(self, preset: str):
        return ((yaml.safe_load(self.text).get("slash_commands") or {}).get(preset) or {}).get("models")


@pytest.fixture
def daemon(tmp_path) -> Daemon:
    return Daemon(tmp_path)


def _comments(text: str) -> int:
    return sum(1 for line in text.splitlines() if line.lstrip().startswith("#"))


def _default(preset: str) -> str:
    return resolve_slash_command_target(preset, {})["model"]


# ── adding ───────────────────────────────────────────────────────────────────


class TestAdd:
    def test_a_typed_name_becomes_a_picker_key_and_the_built_ins_stay(self, daemon):
        before = resolve_model_choices("qwen", daemon.config)
        resp = daemon.add("qwen", NEW)
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["key"] == f"qwen:{NEW}"
        rows = {row["key"]: row for row in body["models"]}
        assert rows[f"qwen:{NEW}"]["model"] == NEW
        # The SEEDING: the user list replaces the built-ins, so the first add wrote them too.
        for model in before:
            key = "qwen" if model == _default("qwen") else f"qwen:{model}"
            assert key in rows, key
        saved = daemon.saved_list("qwen")
        assert saved == [m for m in before if m != _default("qwen")] + [NEW]
        assert _default("qwen") not in saved                      # offered first by the resolver anyway
        assert set(PRESET_MODEL_CHOICES["qwen"]) <= set(resolve_model_choices("qwen", daemon.config))

    def test_the_answer_is_the_catalog_get_api_models_now_serves(self, daemon):
        body = daemon.add("qwen", NEW).json()
        assert body["models"] == daemon.call("GET", "/api/models").json()["models"]

    def test_the_key_is_choosable_at_once(self, daemon):
        assert daemon.pick("beacon:1", f"qwen:{NEW}").status_code == 400      # the boundary, before
        key = daemon.add("qwen", NEW).json()["key"]
        resp = daemon.pick("beacon:1", key)
        assert resp.status_code == 200, resp.text
        assert resp.json()["key"] == key and resp.json()["model"] == NEW
        assert daemon.router._overrides["beacon:1"].provider_config["model"] == NEW

    def test_the_key_survives_a_restart(self, daemon):
        key = daemon.add("qwen", NEW).json()["key"]
        daemon.boot()                                     # a fresh app from the saved file
        assert daemon.config["slash_commands"]["qwen"]["models"][-1] == NEW
        assert daemon.pick("beacon:2", key).status_code == 200
        # …and a choice stored before the restart is restored at boot, not reported as retired.
        restored, skipped = restore_cloud_overrides(_router(), {"beacon:3": key}, daemon.config)
        assert (restored, skipped) == (1, [])

    def test_a_second_add_appends(self, daemon):
        daemon.add("qwen", NEW)
        daemon.add("qwen", "qwen5-mini")
        assert daemon.saved_list("qwen")[-2:] == [NEW, "qwen5-mini"]

    @pytest.mark.parametrize("which", ["built-in", "default", "added"])
    def test_a_name_already_offered_is_a_200_that_writes_nothing(self, daemon, which):
        if which == "added":
            daemon.add("qwen", NEW)
        before = daemon.text
        model = {"built-in": PRESET_MODEL_CHOICES["qwen"][-1], "default": _default("qwen"), "added": NEW}[which]
        resp = daemon.add("qwen", model)
        assert resp.status_code == 200 and resp.json()["key"] == f"qwen:{model}"
        assert daemon.text == before

    def test_the_edit_keeps_every_comment_and_byte(self, daemon):
        before = daemon.text
        daemon.add("qwen", NEW)
        after = daemon.text
        assert after.startswith(before) and _comments(after) == _comments(before)

    def test_a_list_written_as_a_block_is_rewritten_in_place(self, tmp_path):
        text = FILE + (
            "slash_commands:\n"
            "  qwen:\n"
            "    # the owner's own picks\n"
            "    models:\n"
            "    - qwen3.8-flash   # cheap\n"
            "    - qwen4-max\n"
            "  claude:\n"
            "    model: claude-sonnet-5-5\n"
        )
        d = Daemon(tmp_path, text)
        assert d.add("qwen", NEW).status_code == 200
        doc = yaml.safe_load(d.text)
        assert doc["slash_commands"]["qwen"]["models"] == ["qwen3.8-flash", "qwen4-max", NEW]
        assert doc["slash_commands"]["claude"] == {"model": "claude-sonnet-5-5"}
        assert _comments(d.text) == _comments(text)

    def test_an_indented_block_list_too(self, tmp_path):
        text = FILE + "slash_commands:\n  qwen:\n    models:\n      - qwen4-max\n    model: qwen3.8-max\n"
        d = Daemon(tmp_path, text)
        assert d.add("qwen", NEW).status_code == 200
        assert yaml.safe_load(d.text)["slash_commands"]["qwen"] == {"models": ["qwen4-max", NEW],
                                                                     "model": "qwen3.8-max"}


# ── taking a name off ────────────────────────────────────────────────────────


class TestRemove:
    def test_an_added_name_comes_off_and_the_built_ins_stay(self, daemon):
        daemon.add("qwen", NEW)
        resp = daemon.remove("qwen", NEW)
        assert resp.status_code == 200, resp.text
        assert resp.json()["key"] == f"qwen:{NEW}"
        keys = {row["key"] for row in resp.json()["models"]}
        assert f"qwen:{NEW}" not in keys and f"qwen:{PRESET_MODEL_CHOICES['qwen'][-1]}" in keys
        assert NEW not in daemon.saved_list("qwen")
        assert daemon.pick("beacon:1", f"qwen:{NEW}").status_code == 400
        daemon.boot()
        assert daemon.pick("beacon:1", f"qwen:{NEW}").status_code == 400

    def test_the_default_is_409(self, daemon):
        resp = daemon.remove("qwen", _default("qwen"))
        assert resp.status_code == 409 and resp.json()["error"] == "is_default"

    @pytest.mark.parametrize("model", ["never-added", PRESET_MODEL_CHOICES["qwen"][-1]])
    def test_a_name_the_owner_did_not_add_is_404(self, daemon, model):
        daemon.add("qwen", NEW)                         # the built-ins are now in the file's list as well
        before = daemon.text
        resp = daemon.remove("qwen", model)
        assert resp.status_code == 404 and resp.json()["error"] == "not_listed"
        assert daemon.text == before

    def test_a_name_with_a_slash_round_trips(self, daemon):
        assert daemon.add("qwen", "org/qwen5").status_code == 200
        assert daemon.remove("qwen", "org/qwen5").status_code == 200
        assert "org/qwen5" not in daemon.saved_list("qwen")


# ── every refusal ────────────────────────────────────────────────────────────


class TestRefusals:
    def test_an_unknown_preset_is_404(self, daemon):
        for resp in (daemon.add("nope", NEW), daemon.remove("nope", NEW)):
            assert resp.status_code == 404
            assert resp.json() == {"error": "unknown_preset", "message": resp.json()["message"]}

    @pytest.mark.parametrize("model", ["has space", "", "  ", "x" * 201, "quote\"d", "line\nbreak", "#hash", 7, None])
    def test_a_bad_name_is_400_and_writes_nothing(self, daemon, model):
        before = daemon.text
        resp = daemon.add("qwen", model)
        assert resp.status_code == 400 and resp.json()["error"] == "bad_model", resp.text
        assert daemon.text == before

    def test_a_missing_model_is_bad_model_and_an_unknown_field_is_invalid(self, daemon):
        assert daemon.call("POST", "/api/models/qwen/choices", json={}).json()["error"] == "bad_model"
        resp = daemon.call("POST", "/api/models/qwen/choices", json={"model": NEW, "provider": "openai"})
        assert resp.status_code == 400 and resp.json()["error"] == "invalid_request"

    def test_a_bad_name_in_the_path_is_400(self, daemon):
        resp = daemon.remove("qwen", "has space")
        assert resp.status_code == 400 and resp.json()["error"] == "bad_model"

    def test_a_backend_is_409(self, daemon):
        for resp in (daemon.add("4090", NEW), daemon.remove("4090", NEW)):
            assert resp.status_code == 409 and resp.json()["error"] == "backend_preset"
        assert "slash_commands" not in yaml.safe_load(daemon.text)

    def test_no_config_file_is_409(self, daemon):
        daemon.app.state.config_path = None
        resp = daemon.add("qwen", NEW)
        assert resp.status_code == 409 and resp.json()["error"] == "no_config_file"
        assert daemon.pick("beacon:1", f"qwen:{NEW}").status_code == 400     # not live either

    def test_a_file_that_will_not_take_the_edit_is_persist_failed(self, daemon):
        daemon.path.write_text(FILE + "slash_commands: [not, a, mapping]\n", encoding="utf-8")
        before = daemon.text
        resp = daemon.add("qwen", NEW)
        assert resp.status_code == 500 and resp.json()["error"] == "persist_failed"
        assert daemon.text == before
        assert daemon.pick("beacon:1", f"qwen:{NEW}").status_code == 400

    def test_a_scoped_device_is_operator_only(self, daemon):
        before = daemon.text
        scoped = daemon.devices.mint("a scoped phone", "ios")["token"]
        for resp in (daemon.add("qwen", NEW, token=scoped), daemon.remove("qwen", NEW, token=scoped)):
            assert resp.status_code == 403 and resp.json()["error"] == "operator_only"
        assert daemon.text == before


# ── the file edit alone ──────────────────────────────────────────────────────


def test_save_list_with_no_path_is_no_config_file():
    with pytest.raises(mc.ChoiceRefusal) as caught:
        mc.save_list(None, "qwen", [NEW])
    assert caught.value.code == "no_config_file"


def test_save_list_of_a_vanished_file_is_no_config_file(tmp_path):
    with pytest.raises(mc.ChoiceRefusal) as caught:
        mc.save_list(tmp_path / "gone.yaml", "qwen", [NEW])
    assert caught.value.code == "no_config_file"
    assert not (tmp_path / "gone.yaml").exists()


# ── removable flag & subscription plan preservation ──────────────────────────


class TestRemovableFlag:
    def test_only_owner_added_models_are_removable(self, daemon):
        before = {row["key"]: row for row in daemon.call("GET", "/api/models").json()["models"] if not row.get("backend") and not row.get("is_default")}
        assert before and all(row.get("removable") is False for row in before.values())

        post_rows = {row["key"]: row for row in daemon.add("qwen", NEW).json()["models"]}
        assert post_rows[f"qwen:{NEW}"]["removable"] is True
        assert post_rows["qwen"]["removable"] is False
        assert post_rows[f"qwen:{PRESET_MODEL_CHOICES['qwen'][-1]}"]["removable"] is False

        # Survives restart identically.
        daemon.boot()
        after_boot = {row["key"]: row for row in daemon.call("GET", "/api/models").json()["models"]}
        assert after_boot[f"qwen:{NEW}"]["removable"] is True
        assert after_boot["qwen"]["removable"] is False

        # After removal, the custom row is gone and every remaining cloud row is non-removable.
        del_rows = {row["key"]: row for row in daemon.remove("qwen", NEW).json()["models"]}
        assert f"qwen:{NEW}" not in del_rows
        assert all(row.get("removable") is False for row in del_rows.values() if not row.get("backend") and not row.get("is_default"))

    def test_active_subscription_plan_is_preserved_when_adding_and_removing(self, daemon, monkeypatch):
        from prometheus.providers.plans import active_plan, plan_by_id

        coding_plan = plan_by_id("glm", "coding-plan")
        assert coding_plan is not None and coding_plan.endpoint
        monkeypatch.setenv("ZAI_API_KEY", _FAKE_KEY)
        monkeypatch.setenv("ZAI_BASE_URL", coding_plan.endpoint)
        assert active_plan("glm", daemon.config) == "coding-plan"

        added = "glm-5.9-preview"
        resp = daemon.add("glm", added)
        assert resp.status_code == 200, resp.text
        assert active_plan("glm", daemon.config) == "coding-plan"

        rows = {row["key"]: row for row in resp.json()["models"]}
        assert rows[f"glm:{added}"]["removable"] is True
        for plan_model in coding_plan.models:
            key = "glm" if plan_model == _default("glm") else f"glm:{plan_model}"
            assert key in rows and rows[key]["removable"] is False

        rem = daemon.remove("glm", added)
        assert rem.status_code == 200, rem.text
        assert active_plan("glm", daemon.config) == "coding-plan"
        rem_rows = {row["key"]: row for row in rem.json()["models"]}
        assert f"glm:{added}" not in rem_rows
        for plan_model in coding_plan.models:
            key = "glm" if plan_model == _default("glm") else f"glm:{plan_model}"
            assert key in rem_rows and rem_rows[key]["removable"] is False

    def test_catalog_note_reflects_live_adding(self, daemon):
        summary = daemon.call("GET", "/api/models").json()["catalog_note"]["summary"]
        assert "defaults, not limits" in summary.lower()
        assert "no restart" in summary.lower()
