"""Sign in with ChatGPT (OpenAI SIWC) OAuth credential source for OAra Prometheus.

Implements OpenAI's open-source ChatGPT plan usage OAuth 2.0 + OIDC + PKCE flow
(https://developers.openai.com/siwc/token-sharing-open-source) so ChatGPT Plus
and Pro users can sign in and use their ChatGPT plan without an API key, client
secret, or partner key:

    browser PKCE loopback login -> ~/.prometheus/chatgpt_oauth.json -> auto-refresh

Key contract invariants enforced here:
  - Dynamic registration starts with ``client_id=dynamic_agent_client`` and
    ``agent_name_hint="OAra Prometheus"``. Reauthorization reuses the issued
    ``client_id`` and omits ``agent_name_hint``.
  - A stable, opaque ``ext_agent_host_id`` (RFC 9278 JWK thumbprint URI) is
    generated once per host and persisted across sign-ins, sign-outs, and
    account switches.
  - Loopback callback is always ``http://127.0.0.1:<port>/auth/callback``
    (never ``localhost``; scheme/host/path invariant).
  - ID tokens are cryptographically verified against OpenAI's published JWKS
    (signature, ``iss``, ``aud``, ``exp``, ``nbf``, ``nonce``, and ``sub``).
  - Inference permission requires ``chatgpt.tokens.use.direct`` in the token
    response's granted scopes. A valid ID token without that scope is stored
    with ``plan_usage_enabled=False`` and never used for inference.
  - Token refreshes are serialized under a process lock and handle rotating
    refresh tokens and machine-readable refresh errors.
  - Sign-out attempts remote revocation at the OIDC ``revocation_endpoint``
    before clearing local tokens while retaining the issued ``client_id``
    mapping and host ID for future sign-ins.
"""

from __future__ import annotations

import base64
import hashlib
import html
import http.server
import json
import logging
import secrets
import threading
import time
import urllib.parse
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, ed25519, padding, rsa, utils

from prometheus.config.paths import get_config_dir

log = logging.getLogger(__name__)

# --- OpenAI SIWC open-source constants --------------------------------------
ISSUER = "https://auth.openai.com"
AUTHORIZE_URL = f"{ISSUER}/api/accounts/authorize"
TOKEN_URL = f"{ISSUER}/api/accounts/oauth/token"
DISCOVERY_URL = f"{ISSUER}/.well-known/openid-configuration"
JWKS_URL = f"{ISSUER}/.well-known/jwks.json"
RESOURCE = "https://api.openai.com/v1"
MODELS_URL = f"{RESOURCE}/models"
CHATGPT_USAGE_SETTINGS_URL = "https://chatgpt.com/#settings/Usage"

DYNAMIC_CLIENT_ID = "dynamic_agent_client"
AGENT_NAME_HINT = "OAra Prometheus"

IDENTITY_SCOPES: tuple[str, ...] = ("openid", "profile", "email")
PLAN_SCOPES: tuple[str, ...] = (
    "offline_access",
    "resource.invoke",
    "chatgpt.tokens.use.direct",
)
REQUIRED_PLAN_SCOPE = "chatgpt.tokens.use.direct"
ALL_SCOPES = " ".join((*IDENTITY_SCOPES, *PLAN_SCOPES))

DEFAULT_CALLBACK_HOST = "127.0.0.1"
DEFAULT_CALLBACK_PORT = 1455
CALLBACK_PATH = "/auth/callback"

# Refresh before expiry so an in-flight request never races the boundary.
REFRESH_SKEW_SECONDS = 120
ID_TOKEN_CLOCK_SKEW_SECONDS = 60

UNUSABLE_REFRESH_ERRORS: frozenset[str] = frozenset({
    "invalid_grant",
    "invalid_refresh_token",
    "token_expired",
    "refresh_token_expired",
    "refresh_token_invalidated",
    "refresh_token_reused",
})

_VALID_HOST_ID_PREFIXES: tuple[str, ...] = (
    "urn:ietf:params:oauth:jwk-thumbprint:",
    "urn:uuid:",
    "did:key:",
)

_LOCK = threading.Lock()
_JWKS_CACHE: dict[str, Any] = {"keys": [], "fetched_at": 0.0}
_JWKS_TTL_SECONDS = 3600.0


class ChatGPTOAuthError(RuntimeError):
    """Structured error raised during Sign in with ChatGPT OAuth operations."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def _store_path() -> Path:
    return get_config_dir() / "chatgpt_oauth.json"


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def _validate_openai_endpoint(url: str) -> str:
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").lower()
    if parsed.scheme != "https" or not (
        host == "openai.com" or host.endswith(".openai.com")
    ):
        raise ValueError(f"refusing non-OpenAI OAuth endpoint: {url!r}")
    return url


def is_valid_host_id(value: str) -> bool:
    """True when *value* uses one of OpenAI's accepted host-ID URI formats."""
    return isinstance(value, str) and any(
        value.startswith(prefix) and len(value) > len(prefix)
        for prefix in _VALID_HOST_ID_PREFIXES
    )


def generate_host_id() -> str:
    """Generate an RFC 9278 JWK thumbprint URI from a fresh Ed25519 public key.

    OpenAI recommends ``urn:ietf:params:oauth:jwk-thumbprint:...`` derived from a
    public key. OpenAI does not verify possession of the private key in this
    flow, so only the derived public identifier is persisted.
    """
    priv = ed25519.Ed25519PrivateKey.generate()
    pub_bytes = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    # RFC 7638 canonical JSON members for OKP (alphabetical, no whitespace).
    canonical = json.dumps(
        {"crv": "Ed25519", "kty": "OKP", "x": _b64url_encode(pub_bytes)},
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).digest()
    return f"urn:ietf:params:oauth:jwk-thumbprint:sha-256:{_b64url_encode(digest)}"


def _empty_store(host_id: str | None = None) -> dict[str, Any]:
    return {
        "version": 1,
        "ext_agent_host_id": host_id or generate_host_id(),
        "active_client_id": None,
        "accounts": {},
    }


def _read_store() -> dict[str, Any] | None:
    path = _store_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log.warning("chatgpt_oauth: token store is unreadable/corrupt: %s", path)
        return None
    if not isinstance(data, dict):
        return None
    # Support importing a flat single-account credential record too.
    if "accounts" not in data and data.get("client_id"):
        cid = str(data["client_id"])
        host_id = str(data.get("ext_agent_host_id") or "")
        return {
            "version": 1,
            "ext_agent_host_id": host_id if is_valid_host_id(host_id) else generate_host_id(),
            "active_client_id": cid,
            "accounts": {cid: data},
        }
    if not isinstance(data.get("accounts"), dict):
        return None
    return data


def _write_store(data: dict[str, Any]) -> None:
    path = _store_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.chmod(0o600)  # tokens are secrets — owner-only
    tmp.replace(path)


def ensure_host_id() -> str:
    """Return this host's persisted ``ext_agent_host_id``, creating one if absent."""
    with _LOCK:
        store = _read_store()
        if store and is_valid_host_id(str(store.get("ext_agent_host_id", ""))):
            return str(store["ext_agent_host_id"])
        host_id = generate_host_id()
        if store is None:
            store = _empty_store(host_id)
        else:
            store["ext_agent_host_id"] = host_id
        _write_store(store)
        return host_id


def _active_account(store: dict[str, Any] | None) -> dict[str, Any] | None:
    if not store:
        return None
    accounts = store.get("accounts")
    if not isinstance(accounts, dict) or not accounts:
        return None
    active_id = store.get("active_client_id")
    if active_id and active_id in accounts:
        acct = accounts[active_id]
        return acct if isinstance(acct, dict) else None
    return None


def _has_plan_scope(scopes: list[str] | tuple[str, ...]) -> bool:
    return REQUIRED_PLAN_SCOPE in set(scopes)


def _account_can_infer(acct: dict[str, Any] | None) -> bool:
    if not acct:
        return False
    if not acct.get("access_token"):
        return False
    if not acct.get("client_id") or acct.get("client_id") == DYNAMIC_CLIENT_ID:
        return False
    scopes = acct.get("scopes") or []
    return bool(acct.get("plan_usage_enabled", False) and _has_plan_scope(scopes))


def is_logged_in() -> bool:
    """No-network store-presence probe: active ChatGPT account ready for inference."""
    return _account_can_infer(_active_account(_read_store()))


def token_status() -> dict[str, Any]:
    """No-network status summary for CLI / API / UI surfaces."""
    store = _read_store()
    acct = _active_account(store)
    accounts_summary: list[dict[str, Any]] = []
    if store and isinstance(store.get("accounts"), dict):
        for cid, rec in store["accounts"].items():
            if not isinstance(rec, dict):
                continue
            accounts_summary.append({
                "client_id": cid,
                "label": rec.get("label") or rec.get("email") or cid,
                "email": rec.get("email"),
                "signed_in": bool(rec.get("access_token")),
                "plan_usage_enabled": _account_can_infer(rec),
                "active": cid == store.get("active_client_id"),
            })

    if not acct:
        return {
            "logged_in": False,
            "signed_in": False,
            "plan_usage_enabled": False,
            "expires_at": None,
            "email": None,
            "client_id": None,
            "ext_agent_host_id": store.get("ext_agent_host_id") if store else None,
            "accounts": accounts_summary,
        }

    exp = acct.get("expires_at")
    return {
        "logged_in": _account_can_infer(acct),
        "signed_in": bool(acct.get("access_token")),
        "plan_usage_enabled": _account_can_infer(acct),
        "expires_at": float(exp) if isinstance(exp, (int, float)) else None,
        "email": acct.get("email"),
        "client_id": acct.get("client_id"),
        "scopes": list(acct.get("scopes") or []),
        "ext_agent_host_id": store.get("ext_agent_host_id") if store else None,
        "accounts": accounts_summary,
    }


def list_accounts() -> list[dict[str, Any]]:
    """Return all saved ChatGPT account registrations (without tokens)."""
    return list(token_status()["accounts"])


def switch_account(client_id: str) -> bool:
    """Select an already-registered ChatGPT account as active."""
    with _LOCK:
        store = _read_store()
        if not store or client_id not in store.get("accounts", {}):
            return False
        store["active_client_id"] = client_id
        _write_store(store)
        return True


def redact_authorize_url(url: str) -> str:
    """Redact ``id_token_hint`` from an authorization URL before logging."""
    parts = urllib.parse.urlsplit(url)
    params = urllib.parse.parse_qsl(parts.query, keep_blank_values=True)
    redacted = [
        (k, "[REDACTED]" if k == "id_token_hint" else v)
        for k, v in params
    ]
    return urllib.parse.urlunsplit((
        parts.scheme,
        parts.netloc,
        parts.path,
        urllib.parse.urlencode(redacted),
        parts.fragment,
    ))


# --- PKCE & Authorization URL -----------------------------------------------

@dataclass(frozen=True)
class PendingAuthAttempt:
    """Ephemeral state for one in-flight browser OAuth attempt."""

    state: str
    nonce: str
    code_verifier: str
    code_challenge: str
    redirect_uri: str
    is_new_registration: bool
    client_id: str  # dynamic_agent_client for new, or issued client_id for reauth
    ext_agent_host_id: str
    expected_subject: str | None = None


def generate_pkce_pair() -> tuple[str, str]:
    """Generate a PKCE (code_verifier, S256 code_challenge) pair."""
    verifier = secrets.token_urlsafe(64)[:96]
    challenge = _b64url_encode(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


def build_authorize_request(
    *,
    redirect_uri: str,
    ext_agent_host_id: str,
    existing_account: dict[str, Any] | None = None,
    force_consent: bool = False,
) -> tuple[str, PendingAuthAttempt]:
    """Construct the OpenAI SIWC authorization URL and pending attempt record.

    - New registration: ``client_id=dynamic_agent_client`` + ``agent_name_hint``.
    - Returning account: saved issued ``client_id``, omits ``agent_name_hint``,
      sends retained ``id_token_hint`` and ``login_hint`` when present.
    """
    if not is_valid_host_id(ext_agent_host_id):
        raise ValueError(f"invalid ext_agent_host_id: {ext_agent_host_id!r}")

    parsed_redir = urllib.parse.urlparse(redirect_uri)
    if (
        parsed_redir.scheme != "http"
        or parsed_redir.hostname != DEFAULT_CALLBACK_HOST
        or parsed_redir.path != CALLBACK_PATH
        or not parsed_redir.port
    ):
        raise ValueError(
            f"redirect_uri must be http://127.0.0.1:<port>{CALLBACK_PATH}, got {redirect_uri!r}"
        )

    state = secrets.token_urlsafe(32)
    nonce = secrets.token_urlsafe(32)
    verifier, challenge = generate_pkce_pair()

    is_new = existing_account is None or not existing_account.get("client_id")
    client_id = DYNAMIC_CLIENT_ID if is_new else str(existing_account["client_id"])  # type: ignore[index]
    expected_subject = (
        None if is_new else (str(existing_account.get("subject", "")) or None)  # type: ignore[union-attr]
    )

    params: dict[str, str] = {
        "client_id": client_id,
        "ext_agent_host_id": ext_agent_host_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": ALL_SCOPES,
        "resource": RESOURCE,
        "state": state,
        "nonce": nonce,
        "code_challenge_method": "S256",
        "code_challenge": challenge,
    }

    if is_new:
        params["agent_name_hint"] = AGENT_NAME_HINT
    else:
        assert existing_account is not None
        if existing_account.get("id_token"):
            params["id_token_hint"] = str(existing_account["id_token"])
        if existing_account.get("email"):
            params["login_hint"] = str(existing_account["email"])

    if force_consent:
        params["prompt"] = "consent"

    url = f"{AUTHORIZE_URL}?{urllib.parse.urlencode(params)}"
    attempt = PendingAuthAttempt(
        state=state,
        nonce=nonce,
        code_verifier=verifier,
        code_challenge=challenge,
        redirect_uri=redirect_uri,
        is_new_registration=is_new,
        client_id=client_id,
        ext_agent_host_id=ext_agent_host_id,
        expected_subject=expected_subject,
    )
    return url, attempt


def parse_callback_query(
    query: dict[str, list[str]], attempt: PendingAuthAttempt
) -> tuple[str, str]:
    """Validate callback query params and return ``(code, issued_client_id)``."""
    returned_state = (query.get("state") or [""])[0]
    if not returned_state or not secrets.compare_digest(returned_state, attempt.state):
        raise ChatGPTOAuthError("OAuth state mismatch in callback.", code="state_mismatch")

    error = (query.get("error") or [""])[0]
    if error:
        desc = (query.get("error_description") or [""])[0]
        detail = f"{error}: {desc}" if desc else error
        raise ChatGPTOAuthError(f"OpenAI authorization failed ({detail}).", code=error)

    code = (query.get("code") or [""])[0].strip()
    if not code:
        raise ChatGPTOAuthError("OAuth callback missing authorization code.", code="missing_code")

    callback_client_id = (query.get("client_id") or [""])[0].strip()
    if attempt.is_new_registration:
        if not callback_client_id or callback_client_id == DYNAMIC_CLIENT_ID:
            raise ChatGPTOAuthError(
                "Dynamic registration callback did not return an issued client_id.",
                code="missing_client_id",
            )
        issued_client_id = callback_client_id
    else:
        if callback_client_id and callback_client_id != attempt.client_id:
            raise ChatGPTOAuthError(
                "Callback returned a different client_id than the selected account.",
                code="client_id_mismatch",
            )
        issued_client_id = attempt.client_id

    return code, issued_client_id


# --- ID token cryptographic verification (JWKS) -----------------------------

def _jwk_to_public_key(jwk: dict[str, Any]) -> Any:
    kty = jwk.get("kty")
    if kty == "RSA":
        n = int.from_bytes(_b64url_decode(jwk["n"]), "big")
        e = int.from_bytes(_b64url_decode(jwk["e"]), "big")
        return rsa.RSAPublicNumbers(e, n).public_key()
    if kty == "EC":
        crv = jwk.get("crv")
        curves = {
            "P-256": ec.SECP256R1(),
            "P-384": ec.SECP384R1(),
            "P-521": ec.SECP521R1(),
        }
        if crv not in curves:
            raise ChatGPTOAuthError(f"Unsupported EC curve in JWKS: {crv!r}", code="invalid_jwk")
        x = int.from_bytes(_b64url_decode(jwk["x"]), "big")
        y = int.from_bytes(_b64url_decode(jwk["y"]), "big")
        return ec.EllipticCurvePublicNumbers(x, y, curves[crv]).public_key()
    raise ChatGPTOAuthError(f"Unsupported JWK key type: {kty!r}", code="invalid_jwk")


def _verify_jwt_signature(
    signing_input: bytes, signature: bytes, alg: str, jwk: dict[str, Any]
) -> None:
    pub = _jwk_to_public_key(jwk)
    rsa_algs: dict[str, tuple[Any, Any]] = {
        "RS256": (padding.PKCS1v15(), hashes.SHA256()),
        "RS384": (padding.PKCS1v15(), hashes.SHA384()),
        "RS512": (padding.PKCS1v15(), hashes.SHA512()),
        "PS256": (padding.PSS(mgf=padding.MGF1(hashes.SHA256()), salt_length=hashes.SHA256.digest_size), hashes.SHA256()),
        "PS384": (padding.PSS(mgf=padding.MGF1(hashes.SHA384()), salt_length=hashes.SHA384.digest_size), hashes.SHA384()),
        "PS512": (padding.PSS(mgf=padding.MGF1(hashes.SHA512()), salt_length=hashes.SHA512.digest_size), hashes.SHA512()),
    }
    ec_algs: dict[str, tuple[Any, int]] = {
        "ES256": (hashes.SHA256(), 32),
        "ES384": (hashes.SHA384(), 48),
        "ES512": (hashes.SHA512(), 66),
    }

    try:
        if alg in rsa_algs:
            pad, hash_alg = rsa_algs[alg]
            pub.verify(signature, signing_input, pad, hash_alg)
        elif alg in ec_algs:
            hash_alg, coord_len = ec_algs[alg]
            if len(signature) != coord_len * 2:
                raise InvalidSignature()
            r = int.from_bytes(signature[:coord_len], "big")
            s = int.from_bytes(signature[coord_len:], "big")
            der_sig = utils.encode_dss_signature(r, s)
            pub.verify(der_sig, signing_input, ec.ECDSA(hash_alg))
        else:
            raise ChatGPTOAuthError(f"Unsupported ID token alg: {alg!r}", code="invalid_id_token")
    except InvalidSignature as exc:
        raise ChatGPTOAuthError("ID token signature verification failed.", code="invalid_id_token") from exc


def _fetch_jwks(client: httpx.Client, *, force_refresh: bool = False) -> list[dict[str, Any]]:
    now = time.time()
    if not force_refresh and _JWKS_CACHE["keys"] and (now - _JWKS_CACHE["fetched_at"] < _JWKS_TTL_SECONDS):
        return list(_JWKS_CACHE["keys"])
    url = _validate_openai_endpoint(JWKS_URL)
    resp = client.get(url, headers={"Accept": "application/json"})
    resp.raise_for_status()
    body = resp.json()
    keys = body.get("keys")
    if not isinstance(keys, list) or not keys:
        raise ChatGPTOAuthError("OpenAI JWKS response contained no keys.", code="invalid_jwks")
    _JWKS_CACHE["keys"] = keys
    _JWKS_CACHE["fetched_at"] = now
    return list(keys)


def validate_id_token(
    id_token: str,
    *,
    client_id: str,
    expected_nonce: str,
    jwks: list[dict[str, Any]] | None = None,
    http_client: httpx.Client | None = None,
    expected_subject: str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Cryptographically verify an OpenAI OIDC ID token and return its claims."""
    parts = id_token.split(".")
    if len(parts) != 3:
        raise ChatGPTOAuthError("Malformed ID token (expected 3 JWT segments).", code="invalid_id_token")
    header_b64, payload_b64, sig_b64 = parts
    try:
        header = json.loads(_b64url_decode(header_b64).decode("utf-8"))
        claims = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        signature = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ChatGPTOAuthError("Failed to decode ID token.", code="invalid_id_token") from exc

    alg = str(header.get("alg", ""))
    kid = header.get("kid")
    if not alg or alg == "none" or alg.startswith("HS"):
        raise ChatGPTOAuthError(f"Refusing insecure ID token algorithm: {alg!r}", code="invalid_id_token")

    keys = jwks
    if keys is None:
        if http_client is None:
            with httpx.Client(timeout=20.0) as c:
                keys = _fetch_jwks(c)
        else:
            keys = _fetch_jwks(http_client)

    matching = [k for k in keys if (kid is None or k.get("kid") == kid)]
    if not matching and jwks is None:
        if http_client is None:
            with httpx.Client(timeout=20.0) as c:
                keys = _fetch_jwks(c, force_refresh=True)
        else:
            keys = _fetch_jwks(http_client, force_refresh=True)
        matching = [k for k in keys if (kid is None or k.get("kid") == kid)]

    if not matching:
        raise ChatGPTOAuthError(
            f"No matching signing key found in OpenAI JWKS for kid={kid!r}.",
            code="invalid_id_token",
        )

    signing_input = f"{header_b64}.{payload_b64}".encode("ascii")
    _verify_jwt_signature(signing_input, signature, alg, matching[0])

    iss = claims.get("iss")
    if iss != ISSUER:
        raise ChatGPTOAuthError(f"ID token issuer mismatch: {iss!r}", code="invalid_id_token")

    aud = claims.get("aud")
    aud_ok = (aud == client_id) or (isinstance(aud, list) and client_id in aud)
    if not aud_ok:
        raise ChatGPTOAuthError("ID token audience does not match issued client_id.", code="invalid_id_token")

    current = time.time() if now is None else now
    exp = claims.get("exp")
    if not isinstance(exp, (int, float)) or current >= float(exp) + ID_TOKEN_CLOCK_SKEW_SECONDS:
        raise ChatGPTOAuthError("ID token is expired.", code="invalid_id_token")

    nbf = claims.get("nbf")
    if nbf is not None and (not isinstance(nbf, (int, float)) or current < float(nbf) - ID_TOKEN_CLOCK_SKEW_SECONDS):
        raise ChatGPTOAuthError("ID token is not yet valid (nbf).", code="invalid_id_token")

    nonce = claims.get("nonce")
    if not isinstance(nonce, str) or not secrets.compare_digest(nonce, expected_nonce):
        raise ChatGPTOAuthError("ID token nonce mismatch.", code="invalid_id_token")

    sub = str(claims.get("sub", "")).strip()
    if not sub:
        raise ChatGPTOAuthError("ID token missing sub claim.", code="invalid_id_token")

    if expected_subject and not secrets.compare_digest(sub, expected_subject):
        raise ChatGPTOAuthError(
            "Returning sign-in ID token subject does not match the selected account.",
            code="subject_mismatch",
        )

    return claims


# --- Token exchange, persistence & refresh ----------------------------------

def exchange_code(
    *,
    code: str,
    issued_client_id: str,
    attempt: PendingAuthAttempt,
    http_client: httpx.Client | None = None,
    jwks: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Exchange an authorization code for tokens, verify ID token, and persist."""
    if not issued_client_id or issued_client_id == DYNAMIC_CLIENT_ID:
        raise ChatGPTOAuthError("Cannot exchange code without an issued client_id.", code="invalid_client")

    form = {
        "grant_type": "authorization_code",
        "client_id": issued_client_id,
        "code": code,
        "code_verifier": attempt.code_verifier,
        "redirect_uri": attempt.redirect_uri,
        "resource": RESOURCE,
    }

    def _run(client: httpx.Client) -> dict[str, Any]:
        resp = client.post(
            _validate_openai_endpoint(TOKEN_URL),
            data=form,
            headers={"Accept": "application/json"},
        )
        if resp.status_code >= 400:
            err_code = None
            err_desc = resp.text[:300]
            try:
                body = resp.json()
                err_code = body.get("error")
                err_desc = body.get("error_description") or err_code or err_desc
            except ValueError:
                pass
            raise ChatGPTOAuthError(
                f"Token exchange failed (HTTP {resp.status_code}): {err_desc}",
                code=err_code,
            )
        payload = resp.json()
        id_token = str(payload.get("id_token", "")).strip()
        if not id_token:
            raise ChatGPTOAuthError("Token response missing id_token.", code="missing_id_token")

        claims = validate_id_token(
            id_token,
            client_id=issued_client_id,
            expected_nonce=attempt.nonce,
            jwks=jwks,
            http_client=client,
            expected_subject=attempt.expected_subject,
        )
        return _persist_account_tokens(
            payload=payload,
            claims=claims,
            issued_client_id=issued_client_id,
            ext_agent_host_id=attempt.ext_agent_host_id,
            make_active=True,
        )

    if http_client is not None:
        return _run(http_client)
    with httpx.Client(timeout=30.0) as c:
        return _run(c)


def _persist_account_tokens(
    *,
    payload: dict[str, Any],
    claims: dict[str, Any],
    issued_client_id: str,
    ext_agent_host_id: str,
    make_active: bool = True,
) -> dict[str, Any]:
    access_token = str(payload.get("access_token", "")).strip()
    refresh_token = str(payload.get("refresh_token", "")).strip()
    id_token = str(payload.get("id_token", "")).strip()
    token_type = str(payload.get("token_type", "Bearer")).strip() or "Bearer"
    expires_in = int(payload.get("expires_in", 3600))
    raw_scope = str(payload.get("scope", "")).strip()
    scopes = sorted({s for s in raw_scope.split() if s})
    plan_enabled = _has_plan_scope(scopes)

    email = claims.get("email")
    subject = str(claims["sub"])
    now = time.time()
    saved_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    record: dict[str, Any] = {
        "label": f"{email} ({issued_client_id[:14]})" if email else issued_client_id,
        "email": email,
        "issuer": ISSUER,
        "subject": subject,
        "client_id": issued_client_id,
        "ext_agent_host_id": ext_agent_host_id,
        "id_token": id_token,
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": token_type,
        "expires_in": expires_in,
        "expires_at": now + expires_in,
        "scopes": scopes,
        "plan_usage_enabled": plan_enabled,
        "saved_at": saved_at,
    }

    with _LOCK:
        store = _read_store() or _empty_store(ext_agent_host_id)
        if not is_valid_host_id(str(store.get("ext_agent_host_id", ""))):
            store["ext_agent_host_id"] = ext_agent_host_id
        store.setdefault("accounts", {})[issued_client_id] = record
        if make_active:
            store["active_client_id"] = issued_client_id
        _write_store(store)
    return record


def _clear_account_tokens(store: dict[str, Any], client_id: str) -> None:
    """Clear sensitive tokens for *client_id* while keeping registration & host ID."""
    acct = store.get("accounts", {}).get(client_id)
    if isinstance(acct, dict):
        for key in ("access_token", "refresh_token", "id_token", "expires_at", "expires_in"):
            acct.pop(key, None)
        acct["plan_usage_enabled"] = False
    _write_store(store)


def _refresh_active_locked(store: dict[str, Any], acct: dict[str, Any]) -> str | None:
    refresh_token = str(acct.get("refresh_token", "")).strip()
    client_id = str(acct.get("client_id", "")).strip()
    if not refresh_token or not client_id or client_id == DYNAMIC_CLIENT_ID:
        return None

    # Omit scope on refresh to retain the existing grant (per SIWC spec).
    form = {
        "grant_type": "refresh_token",
        "client_id": client_id,
        "refresh_token": refresh_token,
        "resource": RESOURCE,
    }

    try:
        with httpx.Client(timeout=20.0) as client:
            resp = client.post(
                _validate_openai_endpoint(TOKEN_URL),
                data=form,
                headers={"Accept": "application/json"},
            )
    except httpx.HTTPError:
        log.warning("chatgpt_oauth: transient network error during token refresh", exc_info=True)
        return None

    if resp.status_code >= 500:
        log.warning("chatgpt_oauth: token refresh returned HTTP %d; preserving credentials", resp.status_code)
        return None

    if resp.status_code >= 400:
        err_code = ""
        try:
            body = resp.json()
            err_code = str(body.get("error") or (body.get("error_code") or "")).strip()
        except ValueError:
            pass
        if err_code in UNUSABLE_REFRESH_ERRORS:
            log.warning(
                "chatgpt_oauth: refresh token unusable (%s); clearing tokens for %s",
                err_code,
                client_id,
            )
            _clear_account_tokens(store, client_id)
        elif err_code == "invalid_client":
            log.error("chatgpt_oauth: invalid_client during refresh for %s", client_id)
        else:
            log.warning("chatgpt_oauth: token refresh rejected (HTTP %d, %s)", resp.status_code, err_code)
        return None

    payload = resp.json()
    new_access = str(payload.get("access_token", "")).strip()
    if not new_access:
        return None
    new_refresh = str(payload.get("refresh_token", "")).strip() or refresh_token
    new_id_token = str(payload.get("id_token", "")).strip() or acct.get("id_token", "")
    expires_in = int(payload.get("expires_in", 3600))
    raw_scope = str(payload.get("scope", "")).strip()
    scopes = sorted({s for s in raw_scope.split() if s}) if raw_scope else list(acct.get("scopes") or [])
    plan_enabled = _has_plan_scope(scopes)

    acct["access_token"] = new_access
    acct["refresh_token"] = new_refresh
    if new_id_token:
        acct["id_token"] = new_id_token
    acct["expires_in"] = expires_in
    acct["expires_at"] = time.time() + expires_in
    acct["scopes"] = scopes
    acct["plan_usage_enabled"] = plan_enabled
    acct["saved_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
    _write_store(store)

    return new_access if plan_enabled else None


def get_access_token() -> str | None:
    """Return a valid ChatGPT OAuth access token for the active account, or None.

    Transparently refreshes within REFRESH_SKEW_SECONDS of expiry under a
    process lock. Returns None if not signed in or if the account lacks
    the chatgpt.tokens.use.direct scope.
    """
    with _LOCK:
        store = _read_store()
        acct = _active_account(store)
        if not store or not _account_can_infer(acct):
            return None
        assert acct is not None
        expires_at = float(acct.get("expires_at") or 0.0)
        if time.time() < expires_at - REFRESH_SKEW_SECONDS:
            return str(acct["access_token"])
        return _refresh_active_locked(store, acct)


# --- Sign-out & remote revocation -------------------------------------------

def _discover_revocation_endpoint(client: httpx.Client) -> str | None:
    try:
        resp = client.get(
            _validate_openai_endpoint(DISCOVERY_URL),
            headers={"Accept": "application/json"},
        )
        resp.raise_for_status()
        ep = str(resp.json().get("revocation_endpoint", "")).strip()
        if not ep:
            return None
        return _validate_openai_endpoint(ep)
    except Exception:
        log.warning("chatgpt_oauth: could not discover revocation_endpoint", exc_info=True)
        return None


def logout(
    client_id: str | None = None,
    *,
    max_retries: int = 2,
    backoff_seconds: float = 0.5,
) -> dict[str, Any]:
    """Revoke the renewable session remotely and clear local tokens.

    Retains the account's issued client_id mapping and this host's
    ext_agent_host_id per OpenAI's SIWC Accounts & Sessions specification.
    """
    with _LOCK:
        store = _read_store()
        if not store:
            return {"logged_out": False, "remote_revoked": False, "client_id": None}

        target_id = client_id or store.get("active_client_id")
        # The store is JSON, so an account is only ever found under a string id.
        acct = store.get("accounts", {}).get(target_id) if isinstance(target_id, str) and target_id else None
        if (not isinstance(target_id, str) or not isinstance(acct, dict)
                or not (acct.get("access_token") or acct.get("refresh_token"))):
            return {"logged_out": False, "remote_revoked": False, "client_id": target_id}

        refresh_token = str(acct.get("refresh_token", "")).strip()
        issued_cid = str(acct.get("client_id", "")).strip()
        remote_revoked = False

        if refresh_token and issued_cid and issued_cid != DYNAMIC_CLIENT_ID:
            with httpx.Client(timeout=15.0) as client:
                rev_ep = _discover_revocation_endpoint(client)
                if rev_ep:
                    for attempt_idx in range(max_retries + 1):
                        try:
                            resp = client.post(
                                rev_ep,
                                data={
                                    "token": refresh_token,
                                    "token_type_hint": "refresh_token",
                                    "client_id": issued_cid,
                                },
                                headers={"Accept": "application/json"},
                            )
                            if resp.status_code == 200:
                                remote_revoked = True
                                break
                            if resp.status_code < 500:
                                break
                        except httpx.HTTPError:
                            pass
                        if attempt_idx < max_retries and backoff_seconds > 0:
                            time.sleep(backoff_seconds * (2 ** attempt_idx))

        _clear_account_tokens(store, target_id)
        return {
            "logged_out": True,
            "remote_revoked": remote_revoked,
            "client_id": target_id,
        }


# --- Self-hosted VM credential import ---------------------------------------

def import_credentials(source_path: str | Path) -> dict[str, Any]:
    """Import a transferred SIWC credential file while preserving this host's ID."""
    src = Path(source_path).expanduser()
    raw = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Credential file must contain a JSON object.")

    if isinstance(raw.get("accounts"), dict):
        active_id = raw.get("active_client_id")
        incoming_accounts = raw["accounts"]
    elif raw.get("client_id"):
        active_id = str(raw["client_id"])
        incoming_accounts = {active_id: raw}
    else:
        raise ValueError("Credential file is missing client_id / accounts.")

    local_host_id = ensure_host_id()
    with _LOCK:
        store = _read_store() or _empty_store(local_host_id)
        store["ext_agent_host_id"] = local_host_id
        for cid, rec in incoming_accounts.items():
            if not isinstance(rec, dict) or cid == DYNAMIC_CLIENT_ID:
                continue
            imported = dict(rec)
            imported["client_id"] = cid
            imported["ext_agent_host_id"] = local_host_id
            scopes = list(imported.get("scopes") or [])
            imported["plan_usage_enabled"] = _has_plan_scope(scopes)
            if "expires_at" not in imported and imported.get("expires_in"):
                imported["expires_at"] = time.time() + int(imported["expires_in"])
            store.setdefault("accounts", {})[cid] = imported
        if active_id and active_id in store["accounts"]:
            store["active_client_id"] = active_id
        _write_store(store)
        return store


# --- Model catalog listing --------------------------------------------------

def list_models(
    access_token: str | None = None,
    *,
    http_client: httpx.Client | None = None,
) -> list[dict[str, str]]:
    """Query GET https://api.openai.com/v1/models and return visible models.

    Keeps entries where visibility == "list" in server order, returning
    [{"slug": ..., "display_name": ...}] per OpenAI's SIWC docs.
    """
    token = access_token or get_access_token()
    if not token:
        raise ChatGPTOAuthError("Not signed in with ChatGPT plan usage.", code="not_logged_in")

    def _run(client: httpx.Client) -> list[dict[str, str]]:
        resp = client.get(
            _validate_openai_endpoint(MODELS_URL),
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        )
        resp.raise_for_status()
        body = resp.json()
        raw_models = body.get("models") if isinstance(body, dict) else None
        if not isinstance(raw_models, list):
            return []
        out: list[dict[str, str]] = []
        for entry in raw_models:
            if not isinstance(entry, dict):
                continue
            if entry.get("visibility") != "list":
                continue
            slug = str(entry.get("slug", "")).strip()
            if not slug:
                continue
            display = str(entry.get("display_name") or slug).strip()
            out.append({"slug": slug, "display_name": display})
        return out

    if http_client is not None:
        return _run(http_client)
    with httpx.Client(timeout=20.0) as c:
        return _run(c)


# --- Loopback HTTP callback server & interactive browser login --------------

class _LoopbackCallbackServer(http.server.HTTPServer):
    allow_reuse_address = True

    def __init__(self, port: int) -> None:
        self.callback_query: dict[str, list[str]] | None = None
        self.callback_event = threading.Event()
        super().__init__((DEFAULT_CALLBACK_HOST, port), _CallbackHandler)


class _CallbackHandler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path != CALLBACK_PATH:
            self.send_response(404)
            self.end_headers()
            return
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=True)
        server: _LoopbackCallbackServer = self.server  # type: ignore[assignment]
        server.callback_query = query
        server.callback_event.set()

        err = (query.get("error") or [""])[0]
        if err:
            safe_err = html.escape(err)
            body = (
                "<!doctype html><html><body><h2>Sign in with ChatGPT did not complete</h2>"
                f"<p>Error: <code>{safe_err}</code>. You may close this window and return to OAra Prometheus.</p>"
                "</body></html>"
            )
        else:
            body = (
                "<!doctype html><html><body><h2>Signed in to OAra Prometheus</h2>"
                "<p>Authorization received. You may close this window and return to your terminal.</p>"
                "</body></html>"
            )
        encoded = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Never log callback query parameters (code/state/client_id).
        return


def _start_callback_server(port: int) -> _LoopbackCallbackServer:
    try:
        return _LoopbackCallbackServer(port)
    except OSError:
        if port != 0:
            return _LoopbackCallbackServer(0)
        raise


def browser_login(
    *,
    port: int = DEFAULT_CALLBACK_PORT,
    open_browser: bool = True,
    new_account: bool = False,
    account_client_id: str | None = None,
    force_consent: bool = False,
    timeout_seconds: float = 300.0,
    print_fn: Callable[[str], None] = print,
) -> dict[str, Any]:
    """Run the interactive Sign in with ChatGPT loopback OAuth flow."""
    host_id = ensure_host_id()
    store = _read_store()
    existing_account: dict[str, Any] | None = None
    if not new_account and store:
        if account_client_id:
            existing_account = store.get("accounts", {}).get(account_client_id)
            if not existing_account:
                raise ChatGPTOAuthError(
                    f"Saved ChatGPT account {account_client_id!r} not found.",
                    code="account_not_found",
                )
        else:
            existing_account = _active_account(store)

    server = _start_callback_server(port)
    actual_port = server.server_address[1]
    redirect_uri = f"http://{DEFAULT_CALLBACK_HOST}:{actual_port}{CALLBACK_PATH}"
    auth_url, attempt = build_authorize_request(
        redirect_uri=redirect_uri,
        ext_agent_host_id=host_id,
        existing_account=existing_account,
        force_consent=force_consent,
    )

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        mode = "new registration" if attempt.is_new_registration else f"reauthorization ({attempt.client_id})"
        print_fn(f"Continue with ChatGPT ({mode}) — listening on {redirect_uri}")
        print_fn(f"Open this URL in your browser:\n  {auth_url}")
        if open_browser:
            try:
                webbrowser.open(auth_url)
            except Exception:
                pass
        print_fn("Waiting for browser callback...")
        if not server.callback_event.wait(timeout=timeout_seconds):
            raise ChatGPTOAuthError(
                f"Timed out after {int(timeout_seconds)}s waiting for ChatGPT sign-in callback.",
                code="timeout",
            )
        assert server.callback_query is not None
        code, issued_client_id = parse_callback_query(server.callback_query, attempt)
    finally:
        server.shutdown()
        server.server_close()

    record = exchange_code(
        code=code,
        issued_client_id=issued_client_id,
        attempt=attempt,
    )
    if record.get("plan_usage_enabled"):
        print_fn(
            f"Signed in as {record.get('email') or record['subject']} "
            f"(client {record['client_id']}). ChatGPT plan usage enabled."
        )
    else:
        print_fn(
            f"Signed in as {record.get('email') or record['subject']}, "
            "but ChatGPT plan usage was NOT granted (missing chatgpt.tokens.use.direct). "
            "Re-run with --reconsent to enable plan usage, or set OPENAI_API_KEY."
        )
    return record
