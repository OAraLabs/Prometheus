"""Google's newer ``AQ.`` keys are hidden wherever ``AIza`` keys are, and a key pasted as a variable name is not shown.

AI Studio now makes ``AQ.…`` keys instead of ``AIza…`` ones. They are hidden by one shape,
``log_redaction.AQ_KEY_SHAPE``: ``AQ.`` and 30+ key characters with both an upper- and a lower-case letter, so
ordinary text with "AQ." in it (a sentence, a constant, a file name) is left alone. It is used by:

* the log and kept-text redactor (``security/log_redaction.py``), before the ``sk-``/``xai-``/``AIza`` rules;
* the turn-error text sent to every client (``api/turn_errors.py``);
* the permission audit store (``permissions/audit.py``), ahead of its name layer, whose value stops at a dot and so
  masked only the "AQ" of a labelled key; a bare ``AIza`` key there is now masked too;
* the pre-commit scanner (``.githooks/pre-commit``), at the same 30-character floor.

And a value in ``api_key_env`` that is not shaped like a variable name is not printed as one: by ``oara doctor`` (its
local-server rows included), by the boot error for an unset variable, by ``/<preset>`` and by the credential detail.

Every value here is a stand-in, built in pieces so no file holds anything key-shaped.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest

from prometheus.api.turn_errors import _redact, classify_turn_error
from prometheus.permissions.audit import AuditLogger
from prometheus.security.log_redaction import AQ_KEY_SHAPE, REDACTED, RedactingFilter, redact_capture, redact_secrets
from tests.test_doctor_cli import isolated_dirs  # noqa: F401
from tests.test_turn_errors import _HTTPStatusError

REPO = Path(__file__).resolve().parent.parent

#: "AQ." + 48 key characters, mixed case like a real random tail.
AQ_KEY = "AQ" + "." + "Ab" + "Zx9_-" * 9 + "q"
#: The shortest tail that is hidden, and one short of it.
AQ_30 = "AQ" + "." + "Kk" * 15
AQ_29 = "AQ" + "." + "Kk" * 14 + "K"
#: A bare AIza stand-in (39 characters, like a real one).
AIZA_KEY = "AI" + "za" + "Sy" + "Ab9_-" * 7

HIDDEN = [
    "gemini key {k} rejected",
    "Authorization: Bearer {k}",
    "https://generativelanguage.googleapis.com/v1beta/models?key={k}",
    '{{"api_key": "{k}"}}',
    "GEMINI_API_KEY={k}",
    "the key was {k}.",
    "key:{k}",
]

LEFT_ALONE = [
    "Read the FAQ. Then try again.",
    "AQ. is the code on the label.",
    "Set it to AQ.v1 and restart.",
    "IAQ." + "Kk" * 20,                                     # "AQ." inside a longer word is not the start of a key
    AQ_29,                                                  # one short of the tail a key has
    "AQ.." + "Kk" * 20,
    "AQ" + "." + "MAXIMUM_CONCURRENT_CONNECTION_LIMIT",     # a constant: no lower case
    "AQ" + "." + "2024_annual_air_quality_report_final_v2.pdf",  # a file name: no upper case
]


class TestTheRedactor:
    @pytest.mark.parametrize("template", HIDDEN)
    @pytest.mark.parametrize("key", [AQ_KEY, AQ_30], ids=["AQ", "AQ-30"])
    def test_an_aq_key_is_hidden(self, template, key):
        out = redact_secrets(template.format(k=key))
        assert key not in out and key[3:20] not in out and REDACTED in out

    @pytest.mark.parametrize("text", LEFT_ALONE)
    def test_ordinary_text_with_aq_is_left_alone(self, text):
        assert redact_secrets(text) == text

    def test_a_tail_holding_sk_is_hidden_whole(self):
        """Run before the sk- rule: otherwise the head of the key survived beside a redacted sk- piece."""
        key = "AQ" + "." + "Ab" + "Cd3" * 3 + "-sk-" + "Ef4Gh5" * 4
        assert redact_secrets(f"key {key} end") == f"key {REDACTED} end"

    def test_kept_text_too(self):
        kept = redact_capture({"messages": [{"role": "user", "content": f"my new key is {AQ_KEY} ok?"}]})
        assert AQ_KEY not in json.dumps(kept) and REDACTED in json.dumps(kept)

    def test_a_log_line_too(self, caplog):
        logger = logging.getLogger("test_gemini_aq_keys.redaction")
        logger.addFilter(RedactingFilter())
        try:
            with caplog.at_level(logging.INFO, logger=logger.name):
                logger.info("provider said: bad key %s", AQ_KEY)
        finally:
            logger.filters.clear()
        assert AQ_KEY not in caplog.text


class TestTurnErrors:
    def test_an_aq_key_in_a_provider_error_never_reaches_a_client(self):
        body = json.dumps({"error": {"message": f"API key {AQ_KEY} is not valid for this request"}})
        exc = _HTTPStatusError(f"Client error '401': key {AQ_KEY}", 401, body, "generativelanguage.googleapis.com")
        blob = json.dumps(classify_turn_error(exc))
        assert AQ_KEY not in blob and AQ_KEY[3:20] not in blob

    @pytest.mark.parametrize("text", LEFT_ALONE)
    def test_ordinary_text_is_left_alone(self, text):
        assert _redact(text) == text

    def test_the_long_tail_is_required(self):
        assert _redact(f"x {AQ_30} y") == "x <redacted> y"

    def test_it_is_the_redactors_shape(self):
        from prometheus.api import turn_errors

        assert AQ_KEY_SHAPE in turn_errors._SECRET_RE.pattern


class TestTheAuditStore:
    """The store behind audit.db and permission_audit.jsonl, which audit_query reads back into a model's context."""

    @pytest.mark.parametrize("template", [
        "export GEMINI_API_KEY={k}",
        'curl -H "x-goog-api-key: {k}" https://example.invalid',
        '{{"api_key": "{k}"}}',
        "token={k}",
        "echo {k}",
        'printf "first\\n{k}"',
    ])
    @pytest.mark.parametrize("key", [AQ_KEY, AQ_30, AIZA_KEY], ids=["AQ", "AQ-30", "AIza"])
    def test_a_google_key_is_masked_whole(self, template, key):
        out = AuditLogger.redact(template.format(k=key))
        assert key not in out and key[4:20] not in out and "***" in out

    def test_what_is_stored_is_masked(self, tmp_path):
        """Through the logger's own scrub, the only way text enters a stored field."""
        audit = AuditLogger.__new__(AuditLogger)
        stored = audit._scrub(f"export GEMINI_API_KEY={AQ_KEY}", 500)
        assert AQ_KEY[3:] not in stored and AQ_KEY[10:30] not in stored

    @pytest.mark.parametrize("text", LEFT_ALONE)
    def test_ordinary_text_is_left_alone(self, text):
        assert AuditLogger.redact(text) == text


class TestKeyPastedAsAVariableName:
    """A key pasted into ``api_key_env`` must never be printed as "the variable's name"."""

    @pytest.mark.parametrize("provider", ["openai_compatible", "llama_cpp", "vllm", "gemini", "openai"])
    def test_doctor_never_shows_it(self, monkeypatch, isolated_dirs, provider):  # noqa: F811
        from prometheus.cli import doctor as D

        reach, _model = D.check_inference({"model": {"provider": provider, "model": "m", "api_key_env": AQ_KEY,
                                                     "base_url": "http://127.0.0.1:9"}})
        rendered = f"{reach.message} {reach.fix or ''}"
        assert AQ_KEY not in rendered and AQ_KEY[3:20] not in rendered

    @pytest.mark.parametrize("call", ["_resolve_api_key", "_resolve_optional_key", "local_server_headers"])
    def test_the_daemons_own_errors_never_show_it(self, monkeypatch, isolated_dirs, call):  # noqa: F811
        from prometheus.providers import registry

        cfg = {"provider": "openai_compatible", "api_key_env": AQ_KEY}
        fn = getattr(registry, call)
        with pytest.raises(ValueError) as exc:
            fn(cfg, "openai_compatible") if call == "_resolve_api_key" else fn(cfg)
        assert AQ_KEY not in str(exc.value) and AQ_KEY[3:20] not in str(exc.value)
        assert "api_key_env" in str(exc.value), "it still says which field to fix"

    def test_a_real_name_is_still_shown(self, monkeypatch, isolated_dirs):  # noqa: F811
        from prometheus.providers import registry

        monkeypatch.delenv("MY_GEMINI_KEY", raising=False)
        with pytest.raises(ValueError, match="MY_GEMINI_KEY is not set"):
            registry._resolve_api_key({"provider": "gemini", "api_key_env": "MY_GEMINI_KEY"}, "gemini")
        assert registry.shown_key_variable("PROMETHEUS_TELEGRAM_TOKEN_FILE") == "PROMETHEUS_TELEGRAM_TOKEN_FILE"

    def test_the_credential_detail_never_shows_it(self, monkeypatch):
        from prometheus.providers import credentials

        monkeypatch.setenv(AQ_KEY, "x")              # even when a variable of that "name" is set
        status = credentials.credential_status("gemini", AQ_KEY)
        assert AQ_KEY not in json.dumps(status)

    def test_the_bound_is_doctors_bound(self):
        from prometheus.cli import doctor as D
        from prometheus.providers import registry

        assert registry._KEY_VARIABLE_NAME.pattern == D._ENV_NAME_RE.pattern


class TestThePreCommitScanner:
    @staticmethod
    def _provider_key_pattern() -> re.Pattern[str]:
        hook = (REPO / ".githooks" / "pre-commit").read_text(encoding="utf-8")
        m = re.search(r'check_pattern "Provider API key[^"]*" \\\n\s+\'([^\']+)\'', hook)
        assert m, "the provider-key pattern moved; update this test"
        return re.compile(m.group(1))

    def test_it_catches_an_aq_key(self):
        assert self._provider_key_pattern().search(f"GEMINI_API_KEY={AQ_KEY}")

    @pytest.mark.parametrize("text", LEFT_ALONE[:3] + [AQ_29])
    def test_it_leaves_ordinary_text_alone(self, text):
        assert not self._provider_key_pattern().search(text)

    def test_the_redactor_hides_what_the_scanner_stops_at_its_floor(self):
        """Same 30-character floor. The scanner is the wider net (no case rule): it keeps fixtures out of git."""
        assert redact_secrets(AQ_30) == REDACTED and self._provider_key_pattern().search(AQ_30)
        assert redact_secrets(AQ_29) == AQ_29 and not self._provider_key_pattern().search(AQ_29)


# ── Follow-up: every remaining place, credentials with dots, and the daemon's own names ──────────────────────────────

#: A pasted key made only of letters and digits: it passes the 128-character name check a saved machine uses.
ALNUM_KEY = "Kk9" * 14


def _hidden(text: str, *keys: str) -> bool:
    return all(k not in text and k[3:20] not in text for k in keys)


class TestEveryPlaceAKeyVariableIsPrinted:
    def test_a_refused_worker_start(self):
        from prometheus.tasks.worker_route import WorkerRouteRefused, resolve_route

        cfg = {"slash_commands": {"gemini": {"provider": "gemini", "model": "gemini-x", "api_key_env": AQ_KEY}}}
        with pytest.raises(WorkerRouteRefused) as exc:
            resolve_route("gemini", cfg)
        assert _hidden(str(exc.value), AQ_KEY) and "api_key_env" in str(exc.value)

    def test_a_worker_start_still_names_a_real_variable(self, monkeypatch):
        from prometheus.tasks.worker_route import WorkerRouteRefused, resolve_route

        monkeypatch.delenv("MY_GEMINI_KEY", raising=False)
        cfg = {"slash_commands": {"gemini": {"provider": "gemini", "model": "gemini-x", "api_key_env": "MY_GEMINI_KEY"}}}
        with pytest.raises(WorkerRouteRefused, match="needs MY_GEMINI_KEY, which is not set"):
            resolve_route("gemini", cfg)

    @pytest.mark.parametrize("key", [ALNUM_KEY, AQ_KEY], ids=["letters-and-digits", "AQ"])
    async def test_a_saved_machines_status(self, key, isolated_dirs):  # noqa: F811
        from prometheus.providers.backends import BackendSpec, probe_backend

        st = await probe_backend(BackendSpec(name="box", provider="llama_cpp", base_url="http://127.0.0.1:9",
                                             api_key_env=key), 0.1)
        assert st.error and _hidden(st.error, key) and "not set" in st.error

    def test_the_preset_command(self, monkeypatch):
        from unittest.mock import MagicMock

        from prometheus.gateway.commands import cmd_provider_override

        loop = MagicMock()
        loop._model_router.config.overrides_enabled = True
        cfg = {"slash_commands": {"gemini": {"provider": "gemini", "model": "gemini-x", "api_key_env": AQ_KEY}}}
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        text, applied = cmd_provider_override(loop, cfg, "telegram:1", "gemini")
        assert applied is False and _hidden(text, AQ_KEY)
        assert "requires named" not in text and "api_key_env" in text
        loop._model_router.set_override.assert_not_called()

    async def test_the_image_tool(self, monkeypatch):
        from prometheus.tools.builtin.image_generate import ImageGenerateInput, _generate_via_dashscope

        result = await _generate_via_dashscope(ImageGenerateInput(prompt="p", backend="dashscope"),
                                               {"dashscope": {"api_key_env": AQ_KEY}})
        assert result.is_error and _hidden(result.output, AQ_KEY) and "dashscope.api_key_env" in result.output

    async def test_the_video_tool(self, tmp_path):
        from prometheus.tools.base import ToolExecutionContext
        from prometheus.tools.builtin.video_generate import KlingVideoTool, VideoGenerateInput

        cfg = {"kling": {"access_key_env": AQ_KEY, "secret_key_env": ALNUM_KEY + "_-x"}}
        result = await KlingVideoTool().execute(
            VideoGenerateInput(prompt="p"), ToolExecutionContext(cwd=tmp_path, metadata={"config": {"video_generation": cfg}}))
        assert result.is_error and _hidden(result.output, AQ_KEY, ALNUM_KEY)
        assert "kling.access_key_env" in result.output and "kling.secret_key_env" in result.output


class TestTheDaemonsOwnVariableNames:
    """The name the daemon makes for a saved machine's key can be longer than doctor's bound: it is still a name."""

    @pytest.mark.parametrize("machine", ["gaming_pc", "a" * 32])
    def test_it_is_shown(self, machine, monkeypatch, isolated_dirs):  # noqa: F811
        from prometheus.providers import registry
        from prometheus.providers.backend_settings import daemon_key_env

        name = daemon_key_env(machine)
        assert len(name) > 31 and registry.key_variable_name(name) == name
        monkeypatch.delenv(name, raising=False)
        with pytest.raises(ValueError) as exc:
            registry.local_server_headers({"provider": "llama_cpp", "api_key_env": name})
        assert str(exc.value) == f"the key variable {name} is set neither in the environment nor in the env file"

    def test_the_prefix_alone_is_not_a_pass(self):
        from prometheus.providers import registry

        assert registry.key_variable_name("PROMETHEUS_BACKEND_KEY_" + "Ab9.-") is None

    def test_every_copy_of_the_name_bound_agrees(self):
        from prometheus.cli import doctor as D
        from prometheus.infra import voice_remote
        from prometheus.providers import registry

        assert registry._KEY_VARIABLE_NAME.pattern == D._ENV_NAME_RE.pattern == voice_remote._ENV_NAME_RE.pattern


class TestCredentialsWithDotsInTheAuditStore:
    """The label rule's value used to stop at the first dot and keep the rest of the credential."""

    JWT = ".".join(["eyJ" + "hbGciOiJIUzI1NiJ9", "eyJ" + "zdWIiOiJ4In0" + "Qq" * 6, "Sig" + "Zz9_" * 8])
    YA29 = "ya" + "29." + "Ab9_-" * 8
    SG = "SG" + "." + "Idxx" * 5 + "." + "Sec9" * 10
    DP = "dp" + ".pt." + "Tok9" * 10

    @pytest.mark.parametrize("template", ["token={v}", '{{"password": "{v}"}}', "auth: {v}", "API_KEY={v}"])
    @pytest.mark.parametrize("value", ["JWT", "YA29", "SG", "DP"])
    def test_it_is_masked_whole(self, template, value):
        v = getattr(self, value)
        out = AuditLogger.redact(template.format(v=v))
        assert v.split(".")[-1] not in out and "***" in out

    def test_text_without_an_assignment_is_left_alone(self):
        assert AuditLogger.redact("see the token docs. Then retry.") == "see the token docs. Then retry."

    def test_the_value_ends_where_key_characters_end(self):
        assert AuditLogger.redact("token=abc.def then more") == "token=*** then more"
        assert AuditLogger.redact('{"password": "SG.x.y", "user": "will"}') == '{"password=***", "user": "will"}'


class TestApprovalPromptsAndHandoffs:
    @pytest.mark.parametrize("key", [AQ_KEY, AIZA_KEY], ids=["AQ", "AIza"])
    @pytest.mark.parametrize("template", ["echo {k} > ~/.gemini-key", "printf '%s' '{k}'",
                                          "curl -H 'x-goog-api-key: {k}' https://example.invalid"])
    def test_an_approval_prompt_hides_a_google_key(self, key, template):
        out = AuditLogger.redact_for_consent(template.format(k=key))
        assert _hidden(out, key) and "***" in out

    def test_an_approval_prompt_still_shows_the_action(self):
        out = AuditLogger.redact_for_consent(f"echo {AQ_KEY} > ~/.gemini-key")
        assert out == "echo *** > ~/.gemini-key"

    @pytest.mark.parametrize("key", [AQ_KEY, AIZA_KEY], ids=["AQ", "AIza"])
    def test_a_handoff_brief_with_a_google_key_is_refused(self, key):
        from prometheus.handoffs.manager import _SECRET_VALUE_RE

        assert _SECRET_VALUE_RE.search(f"use this key: {key}")
        assert not _SECRET_VALUE_RE.search("Read the FAQ. Then AQ.v1 and AIza-short.")


def test_an_aq_tail_holding_a_slack_prefix_is_hidden_whole():
    key = "AQ" + "." + "Ab" + "ccccc" + "-xoxb-" + "Qq9" * 10
    assert redact_secrets(f"key {key} end") == f"key {REDACTED} end"
