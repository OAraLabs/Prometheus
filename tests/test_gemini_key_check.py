"""A Gemini key is checked where chats go: the free model list, then one one-token chat.

Google's native model list and the OpenAI-style address the daemon sends chats to are separate front doors, so a key
the list accepts is not yet proof the address chats use accepts it. ``providers/key_check.py`` now sends one one-token
chat after the list, to the address the daemon's Gemini provider builds, with the default model and the key as its
only Bearer. The key is ``ok`` only when that chat answers. A 429 there is a good key the provider will not run a chat
for right now (a rate limit or a quota), so it is ``unreachable`` with our sentence saying so, never ``bad_key``. A
list that refuses the key never reaches the chat, so nothing is spent.

Every answer is a stand-in and no real key is used. The stand-in keys are built in pieces, so no file holds anything
key-shaped; one has the ``AQ.`` prefix of the keys AI Studio makes now.
"""

from __future__ import annotations

import json
import logging

import httpx
import pytest

pytest.importorskip("fastapi")

from prometheus.providers import key_check  # noqa: E402
from prometheus.providers.registry import CLOUD_DEFAULTS, ProviderRegistry  # noqa: E402
from tests.test_doctor_cli import isolated_dirs  # noqa: E402,F401
from tests.test_key_check_gemini_xai import (  # noqa: E402,F401
    GEM,
    GEM_CHAT,
    GEMINI_CHAT_OK,
    GEMINI_KEY,
    GEMINI_OK,
    routed,
)
from tests.test_model_settings_routes import Daemon, clean_environment, daemon  # noqa: E402,F401
from tests.test_setup_api_phase2 import config_dir, env_file  # noqa: E402,F401
from tests.test_setup_check_key import Upstream, check, reply  # noqa: E402

#: A stand-in in the shape AI Studio makes now, built in pieces: "AQ." + 48 key characters.
AQ_KEY = "AQ" + "." + "Ab" + "Zx9_-" * 9 + "q"

ACCEPTED = {GEM: GEMINI_OK, GEM_CHAT: GEMINI_CHAT_OK}


def answers(chat: httpx.Response | Exception) -> Upstream:
    return Upstream({GEM: GEMINI_OK, GEM_CHAT: chat})


def _chat_request(up: Upstream) -> httpx.Request:
    [chat] = [r for r in up.requests if r.method == "POST"]
    return chat


class TestTheVerdict:
    @pytest.mark.parametrize("key", [AQ_KEY, GEMINI_KEY], ids=["AQ", "AIza"])
    def test_ok_only_when_the_chat_answers(self, key):
        up = Upstream(dict(ACCEPTED))
        res = check("gemini", key, up)
        assert (res.result, res.status) == ("ok", 200)
        assert [r.method for r in up.requests] == ["GET", "POST"], "the free list first, then the chat"

    @pytest.mark.parametrize("status", [401, 403])
    def test_a_chat_that_refuses_the_key_is_bad_key(self, status):
        res = check("gemini", AQ_KEY, answers(httpx.Response(status, json={"error": {"message": "words"}})))
        assert (res.result, res.status) == ("bad_key", status)

    @pytest.mark.parametrize("status", [400, 404, 500, 503, 302])
    def test_a_chat_answer_that_says_nothing_about_the_key_is_unreachable_and_says_where(self, status):
        """The list accepted the key; the chat is the step that could not tell, and the sentence says so."""
        res = check("gemini", AQ_KEY, answers(httpx.Response(status, json={"error": {"message": "words"}})))
        assert (res.result, res.status) == ("unreachable", status)
        assert res.detail == f"the provider accepted the key for its model list, but a one-token chat answered {status}"

    def test_a_429_is_a_good_key_the_provider_will_not_run_now_never_a_bad_one(self):
        res = check("gemini", AQ_KEY, answers(httpx.Response(429, json={"error": {"status": "RESOURCE_EXHAUSTED"}})))
        assert (res.result, res.status, res.detail) == ("unreachable", 429, key_check.RATE_LIMITED_DETAIL)
        assert "accepted the key" in res.detail and "refused" not in res.detail
        assert "RESOURCE_EXHAUSTED" not in json.dumps(res.as_dict()), "our words, not Google's"

    def test_a_429_on_the_list_is_not_called_an_accepted_key(self):
        """Only the chat's 429 comes after the key was accepted."""
        res = check("gemini", AQ_KEY, Upstream({GEM: httpx.Response(429, json={})}))
        assert (res.result, res.status) == ("unreachable", 429) and res.detail != key_check.RATE_LIMITED_DETAIL

    def test_a_network_failure_on_the_chat_is_unreachable(self):
        assert check("gemini", AQ_KEY, answers(httpx.ConnectError("down"))).result == "unreachable"

    @pytest.mark.parametrize("first", [
        httpx.Response(401, json={}), httpx.Response(403, json={}), httpx.Response(429, json={}),
        httpx.Response(500, json={}), "recorded-bad",
    ], ids=["401", "403", "429", "500", "recorded-API_KEY_INVALID"])
    def test_a_list_that_does_not_accept_the_key_never_reaches_the_chat(self, first):
        answer = reply("gemini_models_bad") if first == "recorded-bad" else first
        up = Upstream({GEM: answer})                    # no chat answer: a chat call would fail the test
        res = check("gemini", AQ_KEY, up)
        assert res.result != "ok" and [r.method for r in up.requests] == ["GET"], "nothing spent"
        if first == "recorded-bad":
            assert (res.result, res.status) == ("bad_key", 400)


class TestTheChatRequest:
    def test_it_goes_where_the_daemons_gemini_provider_sends_chats(self, monkeypatch, isolated_dirs):  # noqa: F811
        monkeypatch.delenv("GEMINI_BASE_URL", raising=False)
        provider = ProviderRegistry.create({"provider": "gemini", "api_key": AQ_KEY,
                                            "model": CLOUD_DEFAULTS["gemini"]["model"]})
        assert provider._base_url == CLOUD_DEFAULTS["gemini"]["base_url"]
        up = Upstream(dict(ACCEPTED))
        check("gemini", AQ_KEY, up)
        chat = _chat_request(up)
        # The provider joins its base with /v1/chat/completions (openai_compat._chat_completions_url, pinned as the
        # daemon's own address in tests/test_cloud_expansion.py); the check must hit exactly that.
        assert (chat.url.scheme, chat.url.host, chat.url.path) == (
            "https", "generativelanguage.googleapis.com", "/v1beta/openai/v1/chat/completions")

    def test_one_credential_as_a_bearer_and_nowhere_else(self):
        up = Upstream(dict(ACCEPTED))
        check("gemini", AQ_KEY, up)
        chat = _chat_request(up)
        assert chat.headers["authorization"] == f"Bearer {AQ_KEY}"
        assert "x-goog-api-key" not in chat.headers, "a second credential beside the Bearer is refused there"
        assert AQ_KEY not in str(chat.url) and "key=" not in str(chat.url)
        assert AQ_KEY not in chat.content.decode()

    def test_the_default_model_and_one_token(self):
        up = Upstream(dict(ACCEPTED))
        check("gemini", AQ_KEY, up)
        assert json.loads(_chat_request(up).content) == {
            "model": CLOUD_DEFAULTS["gemini"]["model"], "max_tokens": 1,
            "messages": [{"role": "user", "content": "hi"}]}

    def test_an_aq_key_is_shaped_like_a_key(self):
        assert key_check._KEY_SHAPE.fullmatch(AQ_KEY)

    def test_nothing_is_logged_with_the_key(self, caplog):
        caplog.set_level(logging.DEBUG)
        check("gemini", AQ_KEY, answers(httpx.Response(429, json={})))
        check("gemini", AQ_KEY, answers(httpx.ConnectError(f"failed; Authorization: Bearer {AQ_KEY}")))
        joined = "\n".join(r.getMessage() for r in caplog.records)
        assert AQ_KEY not in joined and "Authorization" not in joined


class TestTheRoutes:
    def test_setup_answers_ok_and_the_429_sentence_and_never_echoes_the_key(self, routed):  # noqa: F811
        client, auth, holder = routed
        resp = client.post("/api/setup/check-key", json={"provider": "gemini", "api_key": AQ_KEY}, headers=auth)
        assert resp.status_code == 200 and resp.json()["result"] == "ok" and AQ_KEY not in resp.text
        holder["up"] = answers(httpx.Response(429, json={}))
        resp = client.post("/api/setup/check-key", json={"provider": "gemini", "api_key": AQ_KEY}, headers=auth)
        assert resp.json() == {"result": "unreachable", "status": 429, "detail": key_check.RATE_LIMITED_DETAIL}

    def test_saving_a_key_the_provider_will_not_run_now_saves_it_and_says_why(self, daemon):  # noqa: F811
        daemon.upstream = answers(httpx.Response(429, json={}))
        resp = daemon.put(provider="gemini", api_key=AQ_KEY)
        assert resp.status_code == 200 and resp.json()["key_check"]["result"] == "unreachable"
        [notice] = [w for w in resp.json()["warnings"] if w["code"] == "key_unchecked"]
        assert "accepted the key but would not run a chat for it right now" in notice["message"]
        assert "could not be reached" not in notice["message"]
        assert AQ_KEY not in resp.text

    def test_a_key_the_chat_refuses_is_not_saved(self, daemon):  # noqa: F811
        daemon.upstream = answers(httpx.Response(401, json={}))
        before = daemon.text
        resp = daemon.put(provider="gemini", api_key=AQ_KEY)
        assert resp.status_code == 400 and resp.json()["error"] == "key_rejected"
        assert daemon.text == before and daemon.env() == {}


def test_the_rules_at_the_top_say_so():
    doc = key_check.__doc__ or ""
    assert "Gemini is checked with one tiny chat too" in doc and "429" in doc
    assert "Anthropic, OpenAI and xAI use their free model-list call only" in doc
