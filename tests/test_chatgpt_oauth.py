"""Tests for Sign in with ChatGPT (OpenAI SIWC) OAuth + Responses API provider.

All HTTP calls are mocked; cryptographic ID token verification uses real
ephemeral RSA/ECDSA keypairs generated in-process.
"""

from __future__ import annotations

import base64
import json
import time
import urllib.parse
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa, utils

from prometheus.cli.chatgpt_login import main as cli_main
from prometheus.engine.messages import (
    ConversationMessage,
    ImageBlock,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from prometheus.providers import chatgpt_oauth
from prometheus.providers.base import (
    ApiMessageCompleteEvent,
    ApiMessageRequest,
    ApiTextDeltaEvent,
)
from prometheus.providers.credentials import credential_status
from prometheus.providers.openai_compat import OpenAICompatProvider
from prometheus.providers.openai_responses import (
    DISALLOWED_REQUEST_FIELDS,
    DISALLOWED_TOOL_TYPES,
    ChatGPTSiwcError,
    OpenAIResponsesProvider,
    build_responses_payload,
)
from prometheus.providers.registry import ProviderRegistry
from prometheus.providers.stub import UnsupportedContentBlock


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _int_b64u(n: int, length: int | None = None) -> str:
    size = length or max(1, (n.bit_length() + 7) // 8)
    return _b64u(n.to_bytes(size, "big"))


def _make_rsa_jwk_and_jwt(claims: dict[str, Any], *, kid: str = "test-rsa-1") -> tuple[dict[str, Any], str]:
    priv = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pub_nums = priv.public_key().public_numbers()
    jwk = {
        "kty": "RSA",
        "kid": kid,
        "alg": "RS256",
        "use": "sig",
        "n": _int_b64u(pub_nums.n),
        "e": _int_b64u(pub_nums.e),
    }
    header = {"alg": "RS256", "typ": "JWT", "kid": kid}
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    sig = priv.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    return jwk, f"{h_b64}.{p_b64}.{_b64u(sig)}"


def _make_ec_jwk_and_jwt(claims: dict[str, Any], *, kid: str = "test-ec-1") -> tuple[dict[str, Any], str]:
    priv = ec.generate_private_key(ec.SECP256R1())
    pub_nums = priv.public_key().public_numbers()
    jwk = {
        "kty": "EC",
        "crv": "P-256",
        "kid": kid,
        "alg": "ES256",
        "use": "sig",
        "x": _int_b64u(pub_nums.x, 32),
        "y": _int_b64u(pub_nums.y, 32),
    }
    header = {"alg": "ES256", "typ": "JWT", "kid": kid}
    h_b64 = _b64u(json.dumps(header, separators=(",", ":")).encode("utf-8"))
    p_b64 = _b64u(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    signing_input = f"{h_b64}.{p_b64}".encode("ascii")
    der_sig = priv.sign(signing_input, ec.ECDSA(hashes.SHA256()))
    r, s = utils.decode_dss_signature(der_sig)
    raw_sig = r.to_bytes(32, "big") + s.to_bytes(32, "big")
    return jwk, f"{h_b64}.{p_b64}.{_b64u(raw_sig)}"


@pytest.fixture
def store_dir(tmp_path: Path):
    with patch("prometheus.providers.chatgpt_oauth.get_config_dir", return_value=tmp_path):
        chatgpt_oauth._JWKS_CACHE["keys"] = []
        chatgpt_oauth._JWKS_CACHE["fetched_at"] = 0.0
        yield tmp_path


def _seed_store(
    store_dir: Path,
    *,
    client_id: str = "oaiapp_test123",
    access_token: str = "at-fresh",
    refresh_token: str = "rt-fresh",
    id_token: str = "id-tok",
    email: str = "will@oara.ai",
    subject: str = "sub-123",
    expires_at: float | None = None,
    scopes: list[str] | None = None,
    plan_usage_enabled: bool = True,
) -> dict[str, Any]:
    exp = time.time() + 3600 if expires_at is None else expires_at
    sc = (
        ["chatgpt.tokens.use.direct", "email", "offline_access", "openid", "profile", "resource.invoke"]
        if scopes is None
        else scopes
    )
    host_id = chatgpt_oauth.generate_host_id()
    data = {
        "version": 1,
        "ext_agent_host_id": host_id,
        "active_client_id": client_id,
        "accounts": {
            client_id: {
                "label": f"{email} ({client_id[:14]})",
                "email": email,
                "issuer": chatgpt_oauth.ISSUER,
                "subject": subject,
                "client_id": client_id,
                "ext_agent_host_id": host_id,
                "id_token": id_token,
                "access_token": access_token,
                "refresh_token": refresh_token,
                "token_type": "Bearer",
                "expires_in": 3600,
                "expires_at": exp,
                "scopes": sc,
                "plan_usage_enabled": plan_usage_enabled,
                "saved_at": "2026-12-31T00:00:00Z",
            }
        },
    }
    (store_dir / "chatgpt_oauth.json").write_text(json.dumps(data), encoding="utf-8")
    return data


# ---------------------------------------------------------------------------
# Host ID & Authorization URL
# ---------------------------------------------------------------------------

class TestHostIdAndAuthUrl:
    def test_host_id_generated_persisted_and_reused(self, store_dir: Path) -> None:
        h1 = chatgpt_oauth.ensure_host_id()
        h2 = chatgpt_oauth.ensure_host_id()
        assert h1 == h2
        assert h1.startswith("urn:ietf:params:oauth:jwk-thumbprint:sha-256:")
        assert chatgpt_oauth.is_valid_host_id(h1)
        mode = (store_dir / "chatgpt_oauth.json").stat().st_mode & 0o777
        assert mode == 0o600

    def test_is_valid_host_id_formats(self) -> None:
        assert chatgpt_oauth.is_valid_host_id("urn:uuid:12345678-1234-4234-8234-1234567890ab")
        assert chatgpt_oauth.is_valid_host_id("did:key:z6MkhaXgBZDvotDkL5257faiztiGiC2QtKLGpbnnEGta2doK")
        assert not chatgpt_oauth.is_valid_host_id("will@oara.ai")
        assert not chatgpt_oauth.is_valid_host_id("urn:uuid:")

    def test_new_registration_authorize_url(self) -> None:
        host_id = chatgpt_oauth.generate_host_id()
        url, attempt = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:1455/auth/callback",
            ext_agent_host_id=host_id,
        )
        parsed = urllib.parse.urlparse(url)
        assert parsed.scheme == "https"
        assert parsed.netloc == "auth.openai.com"
        assert parsed.path == "/api/accounts/authorize"
        q = urllib.parse.parse_qs(parsed.query)
        assert q["client_id"] == ["dynamic_agent_client"]
        assert q["agent_name_hint"] == ["OAra Prometheus"]
        assert q["ext_agent_host_id"] == [host_id]
        assert q["response_type"] == ["code"]
        assert q["redirect_uri"] == ["http://127.0.0.1:1455/auth/callback"]
        assert q["resource"] == ["https://api.openai.com/v1"]
        assert q["code_challenge_method"] == ["S256"]
        assert "prompt" not in q
        assert "id_token_hint" not in q
        scopes = set(q["scope"][0].split())
        assert {"openid", "profile", "email", "offline_access", "resource.invoke", "chatgpt.tokens.use.direct"} <= scopes
        assert attempt.is_new_registration is True

    def test_reauthorization_omits_agent_name_hint_and_includes_hints(self) -> None:
        host_id = chatgpt_oauth.generate_host_id()
        url, attempt = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:54321/auth/callback",
            ext_agent_host_id=host_id,
            existing_account={
                "client_id": "oaiapp_existing",
                "email": "will@oara.ai",
                "id_token": "secret-id-token",
                "subject": "sub-1",
            },
        )
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert q["client_id"] == ["oaiapp_existing"]
        assert "agent_name_hint" not in q
        assert q["id_token_hint"] == ["secret-id-token"]
        assert q["login_hint"] == ["will@oara.ai"]
        assert "prompt" not in q
        assert attempt.is_new_registration is False
        redacted = chatgpt_oauth.redact_authorize_url(url)
        assert "secret-id-token" not in redacted
        assert "REDACTED" in redacted

    def test_force_consent_adds_prompt_consent(self) -> None:
        host_id = chatgpt_oauth.generate_host_id()
        url, _ = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:1455/auth/callback",
            ext_agent_host_id=host_id,
            existing_account={"client_id": "oaiapp_existing"},
            force_consent=True,
        )
        q = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        assert q["prompt"] == ["consent"]

    @pytest.mark.parametrize(
        "bad_uri",
        [
            "http://localhost:1455/auth/callback",
            "http://127.0.0.1:1455/callback",
            "https://127.0.0.1:1455/auth/callback",
            "http://127.0.0.1/auth/callback",
        ],
    )
    def test_rejects_invalid_redirect_uri(self, bad_uri: str) -> None:
        with pytest.raises(ValueError):
            chatgpt_oauth.build_authorize_request(
                redirect_uri=bad_uri,
                ext_agent_host_id=chatgpt_oauth.generate_host_id(),
            )


# ---------------------------------------------------------------------------
# Callback Parsing & Cryptographic ID Token Validation
# ---------------------------------------------------------------------------

class TestCallbackAndIdToken:
    def test_callback_state_and_error_handling(self) -> None:
        _, attempt = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:1455/auth/callback",
            ext_agent_host_id=chatgpt_oauth.generate_host_id(),
        )
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError) as exc_state:
            chatgpt_oauth.parse_callback_query({"state": ["wrong"], "code": ["c"]}, attempt)
        assert exc_state.value.code == "state_mismatch"

        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError) as exc_denied:
            chatgpt_oauth.parse_callback_query(
                {"state": [attempt.state], "error": ["access_denied"]}, attempt
            )
        assert exc_denied.value.code == "access_denied"

        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError) as exc_missing_cid:
            chatgpt_oauth.parse_callback_query(
                {"state": [attempt.state], "code": ["abc"], "client_id": ["dynamic_agent_client"]},
                attempt,
            )
        assert exc_missing_cid.value.code == "missing_client_id"

        code, cid = chatgpt_oauth.parse_callback_query(
            {"state": [attempt.state], "code": ["abc"], "client_id": ["oaiapp_new1"]},
            attempt,
        )
        assert (code, cid) == ("abc", "oaiapp_new1")

    def test_reauth_rejects_mismatched_callback_client_id(self) -> None:
        _, attempt = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:1455/auth/callback",
            ext_agent_host_id=chatgpt_oauth.generate_host_id(),
            existing_account={"client_id": "oaiapp_a", "subject": "sub-a"},
        )
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError) as exc:
            chatgpt_oauth.parse_callback_query(
                {"state": [attempt.state], "code": ["abc"], "client_id": ["oaiapp_b"]},
                attempt,
            )
        assert exc.value.code == "client_id_mismatch"

    def test_id_token_rs256_and_es256_verification(self) -> None:
        now = time.time()
        claims = {
            "iss": "https://auth.openai.com",
            "aud": "oaiapp_123",
            "sub": "user-sub-1",
            "email": "will@oara.ai",
            "nonce": "nonce-xyz",
            "exp": int(now + 3600),
            "iat": int(now),
        }
        rsa_jwk, rsa_jwt = _make_rsa_jwk_and_jwt(claims)
        verified = chatgpt_oauth.validate_id_token(
            rsa_jwt, client_id="oaiapp_123", expected_nonce="nonce-xyz", jwks=[rsa_jwk]
        )
        assert verified["sub"] == "user-sub-1"

        ec_jwk, ec_jwt = _make_ec_jwk_and_jwt(claims)
        verified_ec = chatgpt_oauth.validate_id_token(
            ec_jwt, client_id="oaiapp_123", expected_nonce="nonce-xyz", jwks=[ec_jwk]
        )
        assert verified_ec["sub"] == "user-sub-1"

    def test_id_token_rejects_bad_claims_and_signature(self) -> None:
        now = time.time()
        base = {
            "iss": "https://auth.openai.com",
            "aud": "oaiapp_123",
            "sub": "user-sub-1",
            "nonce": "nonce-ok",
            "exp": int(now + 3600),
        }
        jwk, jwt_ok = _make_rsa_jwk_and_jwt(base)
        # Tampered payload
        parts = jwt_ok.split(".")
        tampered = f"{parts[0]}.{_b64u(json.dumps({**base, 'sub': 'evil'}).encode())}.{parts[2]}"
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError):
            chatgpt_oauth.validate_id_token(tampered, client_id="oaiapp_123", expected_nonce="nonce-ok", jwks=[jwk])

        # Wrong audience
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError):
            chatgpt_oauth.validate_id_token(jwt_ok, client_id="oaiapp_other", expected_nonce="nonce-ok", jwks=[jwk])

        # Wrong nonce
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError):
            chatgpt_oauth.validate_id_token(jwt_ok, client_id="oaiapp_123", expected_nonce="wrong", jwks=[jwk])

        # Subject mismatch on returning account
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError) as exc_sub:
            chatgpt_oauth.validate_id_token(
                jwt_ok, client_id="oaiapp_123", expected_nonce="nonce-ok", jwks=[jwk], expected_subject="other-sub"
            )
        assert exc_sub.value.code == "subject_mismatch"

        # Expired
        jwk_exp, jwt_exp = _make_rsa_jwk_and_jwt({**base, "exp": int(now - 600)})
        with pytest.raises(chatgpt_oauth.ChatGPTOAuthError):
            chatgpt_oauth.validate_id_token(jwt_exp, client_id="oaiapp_123", expected_nonce="nonce-ok", jwks=[jwk_exp])


# ---------------------------------------------------------------------------
# Code Exchange, Refresh, Logout, Multi-Account & VM Import
# ---------------------------------------------------------------------------

class TestTokenLifecycle:
    def test_exchange_code_with_plan_scope_and_without_plan_scope(self, store_dir: Path) -> None:
        host_id = chatgpt_oauth.ensure_host_id()
        _, attempt = chatgpt_oauth.build_authorize_request(
            redirect_uri="http://127.0.0.1:1455/auth/callback",
            ext_agent_host_id=host_id,
        )
        now = time.time()
        jwk, id_jwt = _make_rsa_jwk_and_jwt({
            "iss": chatgpt_oauth.ISSUER,
            "aud": "oaiapp_live1",
            "sub": "sub-live",
            "email": "will@oara.ai",
            "nonce": attempt.nonce,
            "exp": int(now + 3600),
        })

        def _handler_ok(req: httpx.Request) -> httpx.Response:
            assert str(req.url) == chatgpt_oauth.TOKEN_URL
            body = urllib.parse.parse_qs(req.content.decode("utf-8"))
            assert body["grant_type"] == ["authorization_code"]
            assert body["client_id"] == ["oaiapp_live1"]
            assert body["resource"] == ["https://api.openai.com/v1"]
            assert "client_secret" not in body
            return httpx.Response(200, json={
                "access_token": "at-live",
                "refresh_token": "rt-live",
                "id_token": id_jwt,
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": chatgpt_oauth.ALL_SCOPES,
            })

        with httpx.Client(transport=httpx.MockTransport(_handler_ok)) as client:
            rec = chatgpt_oauth.exchange_code(
                code="auth-code-1",
                issued_client_id="oaiapp_live1",
                attempt=attempt,
                http_client=client,
                jwks=[jwk],
            )
        assert rec["plan_usage_enabled"] is True
        assert chatgpt_oauth.is_logged_in() is True
        assert chatgpt_oauth.get_access_token() == "at-live"

        # Now simulate declined plan scope (identity-only).
        def _handler_no_plan(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={
                "access_token": "at-id-only",
                "refresh_token": "rt-id-only",
                "id_token": id_jwt,
                "token_type": "Bearer",
                "expires_in": 3600,
                "scope": "openid profile email",
            })

        with httpx.Client(transport=httpx.MockTransport(_handler_no_plan)) as client:
            rec2 = chatgpt_oauth.exchange_code(
                code="auth-code-2",
                issued_client_id="oaiapp_live1",
                attempt=attempt,
                http_client=client,
                jwks=[jwk],
            )
        assert rec2["plan_usage_enabled"] is False
        assert chatgpt_oauth.is_logged_in() is False
        assert chatgpt_oauth.get_access_token() is None
        st = chatgpt_oauth.token_status()
        assert st["signed_in"] is True
        assert st["plan_usage_enabled"] is False

    def test_refresh_rotates_token_and_omits_scope(self, store_dir: Path) -> None:
        _seed_store(store_dir, expires_at=time.time() - 10, access_token="at-old", refresh_token="rt-old")
        captured: dict[str, Any] = {}

        def _handler(req: httpx.Request) -> httpx.Response:
            captured["form"] = urllib.parse.parse_qs(req.content.decode("utf-8"))
            return httpx.Response(200, json={
                "access_token": "at-new",
                "refresh_token": "rt-new",
                "expires_in": 3600,
            })

        mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
        with patch("prometheus.providers.chatgpt_oauth.httpx.Client", return_value=mock_client):
            assert chatgpt_oauth.get_access_token() == "at-new"
        assert captured["form"]["grant_type"] == ["refresh_token"]
        assert captured["form"]["client_id"] == ["oaiapp_test123"]
        assert captured["form"]["resource"] == ["https://api.openai.com/v1"]
        assert "scope" not in captured["form"]
        saved = json.loads((store_dir / "chatgpt_oauth.json").read_text())
        assert saved["accounts"]["oaiapp_test123"]["refresh_token"] == "rt-new"

    def test_unusable_refresh_clears_tokens_but_keeps_registration(self, store_dir: Path) -> None:
        seeded = _seed_store(store_dir, expires_at=time.time() - 10)

        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(400, json={"error": "refresh_token_reused"})

        mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
        with patch("prometheus.providers.chatgpt_oauth.httpx.Client", return_value=mock_client):
            assert chatgpt_oauth.get_access_token() is None
        assert chatgpt_oauth.is_logged_in() is False
        saved = json.loads((store_dir / "chatgpt_oauth.json").read_text())
        assert saved["ext_agent_host_id"] == seeded["ext_agent_host_id"]
        assert "oaiapp_test123" in saved["accounts"]
        assert "access_token" not in saved["accounts"]["oaiapp_test123"]

    def test_transient_503_refresh_preserves_credentials(self, store_dir: Path) -> None:
        _seed_store(store_dir, expires_at=time.time() - 10)

        def _handler(req: httpx.Request) -> httpx.Response:
            return httpx.Response(503, json={"detail": "temporarily unavailable"})

        mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
        with patch("prometheus.providers.chatgpt_oauth.httpx.Client", return_value=mock_client):
            assert chatgpt_oauth.get_access_token() is None
        saved = json.loads((store_dir / "chatgpt_oauth.json").read_text())
        assert saved["accounts"]["oaiapp_test123"]["refresh_token"] == "rt-fresh"

    def test_logout_revokes_remotely_and_preserves_host_and_client(self, store_dir: Path) -> None:
        seeded = _seed_store(store_dir)
        calls: list[str] = []

        def _handler(req: httpx.Request) -> httpx.Response:
            calls.append(str(req.url))
            if str(req.url) == chatgpt_oauth.DISCOVERY_URL:
                return httpx.Response(200, json={"revocation_endpoint": "https://auth.openai.com/oauth/revoke"})
            if str(req.url) == "https://auth.openai.com/oauth/revoke":
                form = urllib.parse.parse_qs(req.content.decode("utf-8"))
                assert form["token"] == ["rt-fresh"]
                assert form["token_type_hint"] == ["refresh_token"]
                assert form["client_id"] == ["oaiapp_test123"]
                return httpx.Response(200)
            return httpx.Response(404)

        mock_client = httpx.Client(transport=httpx.MockTransport(_handler))
        with patch("prometheus.providers.chatgpt_oauth.httpx.Client", return_value=mock_client):
            res = chatgpt_oauth.logout(backoff_seconds=0)
        assert res == {"logged_out": True, "remote_revoked": True, "client_id": "oaiapp_test123"}
        assert chatgpt_oauth.is_logged_in() is False
        saved = json.loads((store_dir / "chatgpt_oauth.json").read_text())
        assert saved["ext_agent_host_id"] == seeded["ext_agent_host_id"]
        assert "oaiapp_test123" in saved["accounts"]

    def test_vm_import_preserves_local_host_id(self, store_dir: Path, tmp_path: Path) -> None:
        local_host = chatgpt_oauth.ensure_host_id()
        src = tmp_path / "laptop_creds.json"
        src.write_text(json.dumps({
            "client_id": "oaiapp_laptop",
            "ext_agent_host_id": "urn:uuid:00000000-0000-4000-8000-000000000001",
            "access_token": "at-vm",
            "refresh_token": "rt-vm",
            "expires_in": 3600,
            "scopes": ["chatgpt.tokens.use.direct", "openid"],
        }), encoding="utf-8")
        imported = chatgpt_oauth.import_credentials(src)
        assert imported["ext_agent_host_id"] == local_host
        assert imported["accounts"]["oaiapp_laptop"]["ext_agent_host_id"] == local_host
        assert chatgpt_oauth.is_logged_in() is True

    def test_list_models_filters_visibility_list(self, store_dir: Path) -> None:
        def _handler(req: httpx.Request) -> httpx.Response:
            assert str(req.url) == chatgpt_oauth.MODELS_URL
            assert req.headers["Authorization"] == "Bearer tok-1"
            return httpx.Response(200, json={
                "models": [
                    {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2 Sol", "visibility": "list"},
                    {"slug": "internal-hidden", "display_name": "Hidden", "visibility": "hide"},
                    {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol", "visibility": "list"},
                ]
            })

        with httpx.Client(transport=httpx.MockTransport(_handler)) as client:
            models = chatgpt_oauth.list_models("tok-1", http_client=client)
        assert models == [
            {"slug": "gpt-6.2-sol", "display_name": "GPT-6.2 Sol"},
            {"slug": "gpt-6.1-sol", "display_name": "GPT-6.1 Sol"},
        ]


# ---------------------------------------------------------------------------
# Responses API Provider Constraints & SSE Streaming
# ---------------------------------------------------------------------------

class TestOpenAIResponsesProvider:
    def test_payload_enforces_siwc_constraints(self) -> None:
        req = ApiMessageRequest(
            model="gpt-6.2-sol",
            system_prompt="You are OAra Prometheus.",
            max_tokens=4096,
            messages=[
                ConversationMessage(role="user", content=[TextBlock(text="Hello")]),
                ConversationMessage(
                    role="assistant",
                    content=[ToolUseBlock(id="call_1", name="read_file", input={"path": "a.txt"})],
                ),
                ConversationMessage(
                    role="user",
                    content=[ToolResultBlock(tool_use_id="call_1", content="file body")],
                ),
            ],
            tools=[{
                "name": "read_file",
                "description": "Read a file",
                "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
            }],
        )
        payload = build_responses_payload(req)
        assert payload["store"] is False
        assert payload["stream"] is True
        assert payload["instructions"] == "You are OAra Prometheus."
        assert DISALLOWED_REQUEST_FIELDS.isdisjoint(payload.keys())
        assert all(item.get("role") != "system" for item in payload["input"])
        assert payload["input"][0]["type"] == "message"
        assert payload["input"][1]["type"] == "function_call"
        assert payload["input"][2]["type"] == "function_call_output"
        assert payload["tools"][0]["type"] == "function"
        assert payload["tools"][0]["name"] == "read_file"

    @pytest.mark.parametrize("bad_tool", sorted(DISALLOWED_TOOL_TYPES))
    def test_rejects_disallowed_hosted_tools(self, bad_tool: str) -> None:
        req = ApiMessageRequest(
            model="gpt-6.2-sol",
            messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])],
            tools=[{"type": bad_tool}],
        )
        with pytest.raises(ValueError, match="not supported by Sign in with ChatGPT"):
            build_responses_payload(req)

    def test_rejects_backend_api_url(self) -> None:
        with pytest.raises(ValueError, match="backend-api"):
            OpenAIResponsesProvider(base_url="https://chatgpt.com/backend-api/codex", api_key="tok")

    def test_rejects_images_when_vision_disabled(self) -> None:
        req = ApiMessageRequest(
            model="gpt-6.2-sol",
            messages=[
                ConversationMessage(
                    role="user",
                    content=[ImageBlock(media_type="image/png", data="AAAA", source_path="x.png")],
                )
            ],
        )
        with pytest.raises(UnsupportedContentBlock):
            build_responses_payload(req, allow_images=False)
        ok = build_responses_payload(req, allow_images=True)
        assert ok["input"][0]["content"][0]["type"] == "input_image"

    @pytest.mark.asyncio
    async def test_streams_text_and_tool_calls_to_completion(self) -> None:
        sse_lines = [
            'data: {"type":"response.output_text.delta","delta":"Hello, "}',
            'data: {"type":"response.output_text.delta","delta":"world!"}',
            'data: {"type":"response.output_item.added","item":{"id":"fc_1","type":"function_call","call_id":"call_9","name":"ping","arguments":""}}',
            f"data: {json.dumps({'type': 'response.function_call_arguments.delta', 'item_id': 'fc_1', 'delta': json.dumps({'host': 't2'})})}",
            'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol","usage":{"input_tokens":12,"output_tokens":7,"input_tokens_details":{"cached_tokens":4}}}}',
        ]
        sse_body = ("\n\n".join(sse_lines) + "\n\n").encode("utf-8")

        def _handler(req: httpx.Request) -> httpx.Response:
            assert str(req.url) == "https://api.openai.com/v1/responses"
            assert req.headers["Authorization"] == "Bearer tok-live"
            sent = json.loads(req.content)
            assert sent["store"] is False and sent["stream"] is True
            return httpx.Response(200, content=sse_body, headers={"content-type": "text/event-stream"})

        provider = OpenAIResponsesProvider(api_key=lambda: "tok-live", model="gpt-6.2-sol")
        req = ApiMessageRequest(model="gpt-6.2-sol", messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])])

        async_client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
        with patch("prometheus.providers.openai_responses.httpx.AsyncClient", return_value=async_client):
            events = [e async for e in provider.stream_message(req)]

        deltas = [e.text for e in events if isinstance(e, ApiTextDeltaEvent)]
        assert deltas == ["Hello, ", "world!"]
        done = events[-1]
        assert isinstance(done, ApiMessageCompleteEvent)
        assert done.served_model == "gpt-6.2-sol"
        assert done.usage.input_tokens == 12
        assert done.usage.output_tokens == 7
        assert done.usage.cached_input_tokens == 4
        assert done.stop_reason == "tool_use"
        tool_blocks = [b for b in done.message.content if isinstance(b, ToolUseBlock)]
        assert len(tool_blocks) == 1 and tool_blocks[0].name == "ping" and tool_blocks[0].input == {"host": "t2"}

    @pytest.mark.asyncio
    async def test_stream_failed_and_interrupted_raise_structured_error(self) -> None:
        failed_sse = b'data: {"type":"response.failed","response":{"error":{"code":"subscription_sharing_usage_limit_exceeded","message":"limit reached"}}}\n\n'

        def _handler_fail(req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=failed_sse, headers={"x-request-id": "req_123"})

        provider = OpenAIResponsesProvider(api_key="tok", model="gpt-6.2-sol", max_retries=0)
        req = ApiMessageRequest(model="gpt-6.2-sol", messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])])

        with patch(
            "prometheus.providers.openai_responses.httpx.AsyncClient",
            return_value=httpx.AsyncClient(transport=httpx.MockTransport(_handler_fail)),
        ):
            with pytest.raises(ChatGPTSiwcError) as exc:
                [e async for e in provider.stream_message(req)]
        assert exc.value.code == "subscription_sharing_usage_limit_exceeded"
        assert exc.value.request_id == "req_123"
        assert "chatgpt.com/#settings/Usage" in str(exc.value)

        # Stream ending without response.completed must fail loudly.
        truncated_sse = b'data: {"type":"response.output_text.delta","delta":"partial"}\n\n'
        with patch(
            "prometheus.providers.openai_responses.httpx.AsyncClient",
            return_value=httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=truncated_sse))),
        ):
            with pytest.raises(ChatGPTSiwcError) as exc2:
                [e async for e in provider.stream_message(req)]
        assert exc2.value.code == "stream_interrupted"

    @pytest.mark.asyncio
    async def test_retries_only_transient_503_not_429_or_403(self) -> None:
        attempts = 0

        def _handler_503_then_ok(req: httpx.Request) -> httpx.Response:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return httpx.Response(
                    503,
                    json={"error": {"code": "subscription_sharing_usage_unavailable", "message": "try later"}},
                )
            return httpx.Response(200, content=b'data: {"type":"response.completed","response":{"model":"gpt-6.2-sol","output":[{"type":"message","content":[{"type":"output_text","text":"ok"}]}]}}\n\n')

        real_async_client = httpx.AsyncClient
        provider = OpenAIResponsesProvider(api_key="tok", model="gpt-6.2-sol", max_retries=2, backoff_seconds=0.0)
        req = ApiMessageRequest(model="gpt-6.2-sol", messages=[ConversationMessage(role="user", content=[TextBlock(text="hi")])])
        with patch(
            "prometheus.providers.openai_responses.httpx.AsyncClient",
            side_effect=lambda **kw: real_async_client(transport=httpx.MockTransport(_handler_503_then_ok)),
        ):
            events = [e async for e in provider.stream_message(req)]
        assert attempts == 2
        assert isinstance(events[-1], ApiMessageCompleteEvent)

        # 403 must NOT be retried.
        attempts_403 = 0

        def _handler_403(req: httpx.Request) -> httpx.Response:
            nonlocal attempts_403
            attempts_403 += 1
            return httpx.Response(403, json={"error": {"code": "subscription_sharing_user_not_eligible", "message": "no"}})

        with patch(
            "prometheus.providers.openai_responses.httpx.AsyncClient",
            side_effect=lambda **kw: real_async_client(transport=httpx.MockTransport(_handler_403)),
        ):
            with pytest.raises(ChatGPTSiwcError) as exc403:
                [e async for e in provider.stream_message(req)]
        assert attempts_403 == 1
        assert exc403.value.code == "subscription_sharing_user_not_eligible"


# ---------------------------------------------------------------------------
# Registry, Credentials & CLI Integration
# ---------------------------------------------------------------------------

class TestRegistryCredentialsAndCli:
    def test_registry_picks_responses_provider_when_logged_in(self, store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_store(store_dir)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        prov = ProviderRegistry.create({"provider": "openai", "model": "gpt-6.2-sol"})
        assert isinstance(prov, OpenAIResponsesProvider)
        assert prov.provider_name == "openai"

        # Explicit api_key override still routes to OpenAICompatProvider.
        prov_override = ProviderRegistry.create({"provider": "openai", "model": "gpt-4o", "api_key": "sk-explicit"})
        assert isinstance(prov_override, OpenAICompatProvider)

    def test_credential_status_prefers_chatgpt_subscription(self, store_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _seed_store(store_dir)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        st = credential_status("openai", "OPENAI_API_KEY")
        assert st["mode"] == "subscription"
        assert st["detail"] == "ChatGPT subscription"
        assert st["has_subscription"] is True
        assert st["has_api_key"] is True

    def test_cli_status_and_switch(self, store_dir: Path, capsys: pytest.CaptureFixture[str]) -> None:
        _seed_store(store_dir)
        assert cli_main(["--status"]) == 0
        out = capsys.readouterr().out
        assert "will@oara.ai" in out
        assert "ChatGPT plan usage: enabled" in out
