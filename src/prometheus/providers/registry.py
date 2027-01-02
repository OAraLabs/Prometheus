"""ProviderRegistry — factory that creates the right provider from config.

Maps provider name strings to classes. Reads API keys from environment
variables (api_key_env config field), never from the config file itself.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import urlsplit

from prometheus.providers.base import ModelProvider
from prometheus.providers.anthropic_models import CLAUDE_RUNTIME_DEFAULT
from prometheus.providers.kimi_models import KIMI_DEFAULT

log = logging.getLogger(__name__)

# Default base URLs and models per cloud provider
CLOUD_DEFAULTS: dict[str, dict[str, Any]] = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        # Kept in step with OVERRIDE_PRESETS["gpt"]["model"] — the cross-site
        # consistency test asserts they agree.
        "model": "gpt-5.6-luna",
        "default_env": "OPENAI_API_KEY",
        "default_base_url_env": "OPENAI_BASE_URL",
    },
    "gemini": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai",
        # gemini-3.5-flash-lite is the replacement Google names for gemini-2.5-flash, which it routes there from
        # 2026-12-01 (aistudio.google.com/docs/deprecations, read 2026-11-23). Stable; tools and images supported.
        "model": "gemini-3.5-flash-lite",
        "default_env": "GEMINI_API_KEY",
        "default_base_url_env": "GEMINI_BASE_URL",
    },
    "xai": {
        "base_url": "https://api.x.ai/v1",
        # Explicit grok-4.7 — aliases (grok-3/grok-4/-latest) serve grok-4.3 on the OAuth surface (probed 2026-07-10
        # and 2026-12-02); grok-4.7 was served as itself (2026-12-02). See OVERRIDE_PRESETS.
        "model": "grok-4.7",
        "default_env": "XAI_API_KEY",
        "default_base_url_env": "XAI_BASE_URL",
    },
    "anthropic": {
        "model": CLAUDE_RUNTIME_DEFAULT,
        "default_env": "ANTHROPIC_API_KEY",
        "default_base_url_env": "ANTHROPIC_BASE_URL",
    },
    # -- CLOUD EXPANSION (2026-07) — endpoints/models verified 2026-07-05 --
    "deepseek": {
        # DeepSeek serves /v1/chat/completions with or without the /v1
        # prefix; the bare host is their documented base.
        "base_url": "https://api.deepseek.com",
        # `deepseek-flash` is the current name (api-docs.deepseek.com, read
        # 2026-09-21); `deepseek-v4-flash` remains accepted as a legacy alias,
        # and the pre-V4 `deepseek-chat` / `deepseek-reasoner` aliases are
        # deprecated. The reasoning flagship is `deepseek-v4-pro` (pin it via
        # slash_commands.deepseek.model or model.model in prometheus.yaml).
        "model": "deepseek-flash",
        "default_env": "DEEPSEEK_API_KEY",
        "default_base_url_env": "DEEPSEEK_BASE_URL",
    },
    "kimi": {
        # Moonshot AI international endpoint. A separate CN endpoint
        # (https://api.moonshot.cn/v1) exists with SEPARATE keys — point
        # base_url there in config if your key is CN-issued.
        "base_url": "https://api.moonshot.ai/v1",
        # kimi-k2.6 was closed to accounts made since 2026-11-01 and due to retire at the end of December 2026; the
        # default and why it was chosen are in providers/kimi_models.py.
        "model": KIMI_DEFAULT,
        "default_env": "MOONSHOT_API_KEY",
        "default_base_url_env": "MOONSHOT_BASE_URL",
    },
    "glm": {
        # Z.ai (Zhipu) — note the nonstandard /api/paas/v4 path prefix; the
        # OpenAI-compat provider appends /chat/completions to version-suffixed
        # bases (see openai_compat._chat_completions_url). CN mainland
        # endpoint (https://open.bigmodel.cn/api/paas/v4) has the same shape.
        "base_url": "https://api.z.ai/api/paas/v4",
        "model": "glm-5.3",
        "default_env": "ZAI_API_KEY",
        "default_base_url_env": "ZAI_BASE_URL",
    },
    "openrouter": {
        # One account for many vendors' models, OpenAI-compatible. Beacon's "Sign in with OpenRouter" produces the
        # key; setup (POST /api/setup/configure {"provider": "openrouter", "api_key": ...}) stores it.
        "base_url": "https://openrouter.ai/api/v1",
        # A mid-tier PAID model, never a free one: free models are capped at 50 requests a day and their hosts
        # often train on what they are sent. The id is OpenRouter's own (vendor/model); it is the entry in their
        # public catalog (GET /api/v1/models, read 2026-10-11): $2 / $10 per Mtok, tool calls supported. Recorded
        # in tests/fixtures/provider_key_checks/openrouter_default_model.json, which the tests hold this to.
        "model": "anthropic/claude-sonnet-5",
        "default_env": "OPENROUTER_API_KEY",
        "default_base_url_env": "OPENROUTER_BASE_URL",
    },
    "mimo": {
        # Xiaomi MiMo first-party hosted platform.
        "base_url": "https://api.xiaomimimo.com/v1",
        "model": "mimo-v2.6-pro",
        "default_env": "MIMO_API_KEY",
        "default_base_url_env": "MIMO_BASE_URL",
    },
    "qwen": {
        # Alibaba Cloud Model Studio, OpenAI-compatible surface.
        #
        # This default is the INTERNATIONAL PAY-AS-YOU-GO endpoint: it takes an
        # ordinary `sk-` Model Studio key and carries no usage-scope
        # restriction. It is the only Alibaba surface a general-purpose daemon
        # can point at without reading their acceptable-use terms first.
        #
        # The subscription plans are SEPARATE hosts with SEPARATE keys, and the
        # pairs are not interchangeable (Alibaba: the keys and base URLs "are
        # completely isolated and must be used in matching pairs"). Both also
        # restrict usage to interactive programming tools / agents — NOT
        # automated scripts, application backends, or non-interactive calls.
        # This default is also the WRONG endpoint for a WORKSPACE-scoped key: a
        # key issued against a workspace 403s here and must use that workspace's
        # own host (https://ws-<id>.<region>.maas.aliyuncs.com/compatible-mode/v1).
        # That hostname identifies the account, so set QWEN_BASE_URL in the env
        # file rather than base_url in yaml — see _resolve_base_url below.
        #
        # Other hosts, all reachable the same way:
        #   Token Plan (Team):
        #     https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
        #   Coding Plan:
        #     https://coding-intl.dashscope.aliyuncs.com/v1
        #   US region: https://dashscope-us.aliyuncs.com/compatible-mode/v1
        "base_url": "https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
        # Kept in step with OVERRIDE_PRESETS["qwen"]["model"] — this one is the
        # fallback for `model.provider: qwen` as the PRIMARY, where no preset
        # supplies a model. Cheaper tiers pin via slash_commands.qwen.model.
        "model": "qwen3.8-max",
        # Deliberately NOT DASHSCOPE_API_KEY: that var is the WAN 2.5 image
        # backend's, and it addresses a different host (…/api/v1). Sharing one
        # var would mean a text key that breaks image generation, or vice versa.
        "default_env": "QWEN_API_KEY",
        "default_base_url_env": "QWEN_BASE_URL",
    },
    "huggingface": {
        # Hugging Face Inference Providers, OpenAI-compatible router
        # (huggingface.co/docs/inference-providers/tasks/chat-completion).
        # Model ids are Hub ids, optionally suffixed :fastest, :cheapest or
        # a provider name. The default was live on 33 providers, all with tool
        # support (GET /v1/models, read 2026-12-31).
        "base_url": "https://router.huggingface.co/v1",
        "model": "zai-org/GLM-5.3-Flash",
        "default_env": "HF_TOKEN",
        "default_base_url_env": "HUGGINGFACE_BASE_URL",
    },
}

# Providers that use the OpenAI-compatible wire format
_OPENAI_COMPAT_PROVIDERS = {
    "openai", "gemini", "xai", "deepseek", "kimi", "glm", "mimo", "qwen", "openrouter", "huggingface",
}

# Local servers that speak the OpenAI wire but are NOT cloud services: LM Studio
# and vLLM. `oara setup` detects both (see cli/init.py LOCAL_SERVERS) and writes
# their names straight into model.provider — and for the whole life of that
# detector neither name existed here, so a fresh install that found LM Studio on
# :1234 wrote a config whose first boot died on
# `ValueError: Unknown provider: 'lm_studio'`. Setup reported success.
#
# Deliberately NOT in _OPENAI_COMPAT_PROVIDERS, which is the CLOUD set: that
# membership is what `is_cloud()` answers (cost accounting, teacher/student
# corpus labelling) and what routes key resolution through `_resolve_api_key`,
# which RAISES when no key is configured. Neither server needs a key.
# openai_compatible: an app that answers only as OpenAI-compatible (setup's probe
# could not say which app it is). Always configured with its own base_url.
_LOCAL_OPENAI_COMPAT_PROVIDERS = {"lm_studio", "vllm", "tensorfold", "openai_compatible"}

# Endpoints for the local OpenAI-compatible servers above. Separate from
# CLOUD_DEFAULTS on purpose: that dict is iterated as "the cloud catalogue"
# (web/server.py builds /api/models from it), so putting a localhost server in
# it would advertise a cloud provider that does not exist. The base URLs match
# what the setup detector probes, so a detected server and a hand-written config
# resolve identically.
LOCAL_OPENAI_COMPAT_DEFAULTS: dict[str, dict[str, Any]] = {
    "lm_studio": {
        "base_url": "http://localhost:1234/v1",
        "default_base_url_env": "LM_STUDIO_BASE_URL",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "default_base_url_env": "VLLM_BASE_URL",
    },
    "tensorfold": {
        "base_url": "http://localhost:8080/v1",
        "default_base_url_env": "TENSORFOLD_BASE_URL",
    },
    "openai_compatible": {
        "base_url": "",
        "default_base_url_env": "OPENAI_COMPATIBLE_BASE_URL",
    },
}


def speaks_openai_wire(provider_name: str) -> bool:
    """Is *provider_name* served by ``OpenAICompatProvider`` (or its TensorFold subclass)?"""
    return provider_name in _OPENAI_COMPAT_PROVIDERS | _LOCAL_OPENAI_COMPAT_PROVIDERS


# The bearer sent to a local OpenAI-compatible server that was started without
# authentication. OpenAI-shaped clients must send *something* — an empty
# Authorization header is what `_resolve_bearer` refuses — and both LM Studio
# and an unkeyed vLLM ignore the value. A vLLM started with `--api-key` is
# still configurable the normal way: set `api_key_env` and this is not used.
LOCAL_PLACEHOLDER_BEARER = "local"

# Providers that serve from a box you own — the single shared list across the
# backend registry, worker routing, bot queue/spend, fallback, and telemetry.
# Both build their request body with the shared OpenAI-shape builder, so both
# can carry an `image_url` part.
LOCAL_PROVIDERS: frozenset[str] = frozenset({"llama_cpp", "ollama"}) | frozenset(_LOCAL_OPENAI_COMPAT_PROVIDERS)
_LOCAL_PROVIDERS = LOCAL_PROVIDERS

# Every key ProviderRegistry.create reads, per provider. A router rule or
# fallback entry carrying any other key is refused at load: a key create()
# never reads is a setting that silently does nothing (an `api_key_env` on an
# Ollama entry sends no key at all). Pinned to create() itself by
# tests/test_model_router.py, which records the keys it actually reads.
_KEYED_ENDPOINT_KEYS = frozenset({
    "provider", "api_key", "api_key_env", "base_url", "base_url_env", "model", "timeout",
})
PROVIDER_CONFIG_KEYS: dict[str, frozenset[str]] = {
    **{
        name: _KEYED_ENDPOINT_KEYS | {"vision", "max_tokens"}
        for name in _OPENAI_COMPAT_PROVIDERS
    },
    **{
        name: _KEYED_ENDPOINT_KEYS | {"vision", "max_tokens", "thinking", "suppress_thinking"}
        for name in _LOCAL_OPENAI_COMPAT_PROVIDERS
    },
    "anthropic": _KEYED_ENDPOINT_KEYS | {"prompt_caching"},
    "llama_cpp": frozenset({
        "provider", "base_url", "timeout", "thinking", "suppress_thinking", "api_key", "api_key_env"}),
    "ollama": frozenset({"provider", "base_url", "timeout", "thinking", "suppress_thinking"}),
    "stub": frozenset({"provider", "base_url", "timeout"}),
}


def _provider_defaults(provider_name: str) -> dict[str, Any]:
    """Built-in endpoint/key defaults for a provider, cloud or local.

    Two dicts rather than one because the cloud dict doubles as the catalogue
    /api/models publishes; this is the single read point that spans both.
    """
    return (
        CLOUD_DEFAULTS.get(provider_name)
        or LOCAL_OPENAI_COMPAT_DEFAULTS.get(provider_name)
        or {}
    )


#: Providers asked at the root of their server: every path is added here (llama.cpp's ``/props``, Ollama's
#: ``/api/chat``, ``/v1/…`` for both). The others take the OpenAI base address, which ends in ``/v1``.
ROOT_ADDRESS_PROVIDERS: frozenset[str] = frozenset({"llama_cpp", "ollama"})


def provider_base_url(provider: str | None, url: str | None) -> str:
    """*url* as *provider* is asked at it: no trailing slash and, for a provider asked at its server's root, without
    one trailing ``/v1``.

    People copy the address an OpenAI-style client takes, ``http://gpu-box:8080/v1``; it names the same server as
    ``http://gpu-box:8080``. The one place that says so: the check, a saved machine, the provider and the main
    model's address all read it here, some of them one after the other. So a llama.cpp or Ollama that is itself served
    under a path ending in ``/v1`` (asked at ``…/v1/v1/models``) cannot be named.
    """
    base = str(url or "").rstrip("/")
    if provider not in ROOT_ADDRESS_PROVIDERS or not base.endswith("/v1"):
        return base
    try:
        path = urlsplit(base).path
    except ValueError:
        return base
    return base[: -len("/v1")].rstrip("/") if path.endswith("/v1") else base


def resolve_model_base_url(
    model_cfg: Mapping[str, Any] | None, *, read_variable: Callable[[str], str] | None = None,
) -> str:
    """The address the configured provider is reached at, for a caller that probes it (doctor): ``model.base_url``,
    else the provider's base-URL variable, else its default (llama.cpp :8080, Ollama :11434, LM Studio :1234/v1,
    vLLM :8000/v1). The same answers ``create()`` and the backend registry reach it at. Empty for a cloud provider
    with none configured. *read_variable* reads the variable for a caller that runs without the env file loaded
    (``read_key_variable``); by default it comes from the environment, as in ``create()``."""
    cfg = dict(model_cfg or {})
    provider = str(cfg.get("provider") or "llama_cpp")
    if provider == "llama_cpp":
        return provider_base_url(provider, cfg.get("base_url") or "http://localhost:8080")
    if provider == "ollama":
        return provider_base_url(provider, cfg.get("base_url") or "http://localhost:11434")
    return _resolve_base_url(cfg, provider, read_variable).rstrip("/")


def _resolve_base_url(
    config: dict[str, Any], provider_name: str, read_variable: Callable[[str], str] | None = None,
) -> str:
    """Resolve the API base URL from config, environment, or the built-in default.

    Mirrors :func:`_resolve_api_key`'s shape on purpose, because a base URL can
    be as account-identifying as a key. Alibaba Model Studio is the motivating
    case: a workspace-scoped endpoint embeds the workspace id in its hostname
    (``https://ws-<id>.<region>.maas.aliyuncs.com/compatible-mode/v1``), and a
    key issued for that workspace 403s against the shared regional host. That
    URL belongs in the 0600 env file next to the key, not in a yaml file that
    gets copied between checkouts and pasted into issues.

    Checks, in order:
      1. ``config["base_url"]`` — explicit, wins outright.
      2. ``config["base_url_env"]``, else the provider's
         ``default_base_url_env`` — read from the environment if set.
      3. ``CLOUD_DEFAULTS[provider]["base_url"]`` — the shared public endpoint.

    Unlike the key resolver this never raises: an unset variable simply falls
    through to the default, so adding a ``*_BASE_URL`` name costs nothing until
    someone actually exports it.
    """
    direct = config.get("base_url", "")
    if direct:
        return str(direct)

    defaults = _provider_defaults(provider_name)
    env_name = config.get("base_url_env", "") or defaults.get("default_base_url_env", "")
    if env_name:
        from_env = (read_variable(env_name) if read_variable else os.environ.get(env_name, "")).strip()
        if from_env:
            log.info(
                "Provider %s: base URL from %s (overriding the default endpoint)",
                provider_name, env_name,
            )
            return from_env

    return str(defaults.get("base_url", ""))


#: What ``api_key_env`` must look like to be printed as a variable's NAME: the bound ``cli/doctor._ENV_NAME_RE`` uses
#: (a test pins the copies agree), or the name the daemon makes itself for a saved machine's key
#: (``backend_settings.daemon_key_env``: its prefix and an upper-cased machine name of up to 32 characters). Anything
#: else may be the key itself, pasted into the wrong field, so it is never printed.
_KEY_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]{0,30}")
_DAEMON_KEY_VARIABLE = re.compile(r"PROMETHEUS_BACKEND_KEY_[A-Z0-9_]{1,32}")

#: Said in place of a value in ``api_key_env`` that is not shaped like a variable name.
HIDDEN_KEY_VARIABLE = ("the value in api_key_env is not shown: it is not shaped like a variable name, so it may be "
                       "the key itself")


def key_variable_name(value: object) -> str | None:
    """A configured ``api_key_env`` when it may be printed as a variable's name; None when it must not be shown."""
    text = str(value or "")
    if _KEY_VARIABLE_NAME.fullmatch(text) or _DAEMON_KEY_VARIABLE.fullmatch(text):
        return text
    return None


def shown_key_variable(value: object) -> str:
    """For use inside a sentence: the variable's name, or "the variable named in api_key_env"."""
    return key_variable_name(value) or "the variable named in api_key_env"


def _resolve_api_key(config: dict[str, Any], provider_name: str) -> str:
    """Resolve the API key from config or environment.

    Checks (in order):
      1. config["api_key"] — direct key (not recommended)
      2. config["api_key_env"] — name of env var to read
      3. CLOUD_DEFAULTS[provider_name]["default_env"] — fallback env var
    """
    # Direct key (e.g. from test configs)
    direct = config.get("api_key", "")
    if direct:
        return direct

    # Explicit env var name
    env_name = config.get("api_key_env", "")
    if env_name:
        key = os.environ.get(env_name, "")
        if key:
            return key
        raise ValueError(_unset_key_variable(env_name))

    # Default env var for this provider
    defaults = CLOUD_DEFAULTS.get(provider_name, {})
    default_env = defaults.get("default_env", "")
    if default_env:
        key = os.environ.get(default_env, "")
        if key:
            return key
        raise ValueError(
            f"No API key configured for {provider_name}. "
            f"Set {default_env} or add api_key_env to your config."
        )

    raise ValueError(f"No API key source found for provider {provider_name}")


def _resolve_optional_key(config: Mapping[str, Any]) -> str | None:
    """An optional key for a server you own that may be started with one (llama.cpp's ``--api-key``).

    ``api_key`` (direct), else the variable ``api_key_env`` names. A named variable that is unset raises, as it
    does for every provider: asking for a key and getting silence is a mistake worth hearing about. Neither set
    (or both empty, as a template leaves them) means no key, the normal state of a server on your own desk.
    """
    direct = config.get("api_key", "")
    env_name = config.get("api_key_env", "")
    if direct:
        return str(direct)
    if env_name:
        key = read_key_variable(str(env_name))
        if key:
            return key
        raise ValueError(_unset_key_variable(env_name))
    return None


def _unset_key_variable(env_name: object) -> str:
    name = key_variable_name(env_name)
    if name is None:
        return (f"No API key is set for this model ({HIDDEN_KEY_VARIABLE}). Set api_key_env to the NAME of the "
                f"variable that holds the key, then export that variable or add it to the env file.")
    return f"Environment variable {name} is not set. Set it with: export {name}=your-key"


def read_key_variable(name: str) -> str:
    """A key variable's value where the daemon finds it: the environment, then the env file.

    For callers that run without the env file loaded into the environment (``oara doctor``, the terminal chat).
    Empty when it is set in neither.
    """
    value = os.environ.get(name, "")
    if value:
        return value
    try:
        from prometheus.config.env_file import parse_env_file

        return parse_env_file().get(name, "")
    except OSError as exc:
        log.warning("cannot read the env file for $%s (%s)", name, type(exc).__name__)
        return ""


def local_server_headers(model_cfg: Mapping[str, Any] | None) -> dict[str, str]:
    """The ``Authorization`` header a probe of the configured local server sends, or none.

    The same key the provider sends (``api_key``, else the variable ``api_key_env`` names), for llama.cpp and the
    local OpenAI-compatible servers; Ollama takes no key, so it gets none. The variable is read from the environment,
    then the env file. A named variable set in neither is a ``ValueError`` naming it, so a probe can say that instead
    of "not responding".
    """
    cfg = model_cfg or {}
    provider = str(cfg.get("provider") or "llama_cpp")
    if provider != "llama_cpp" and provider not in _LOCAL_OPENAI_COMPAT_PROVIDERS:
        return {}
    direct = cfg.get("api_key", "")
    env_name = cfg.get("api_key_env", "")
    key = str(direct) if direct else (read_key_variable(str(env_name)) if env_name else "")
    if env_name and not key:
        name = key_variable_name(env_name)
        if name is None:
            raise ValueError(f"the key for this server is set neither in the environment nor in the env file "
                             f"({HIDDEN_KEY_VARIABLE})")
        raise ValueError(f"the key variable {name} is set neither in the environment nor in the env file")
    return {"Authorization": f"Bearer {key}"} if key else {}


def _resolve_local_bearer(config: dict[str, Any], provider_name: str) -> str:
    """Bearer for a local OpenAI-compatible server.

    A configured key still wins and still raises when its variable is unset —
    asking for `api_key_env: VLLM_KEY` and getting silence is a mistake worth
    hearing about. Only the UNCONFIGURED case falls back to the placeholder,
    because "no key" is the normal state of a server on your own desk, not an
    error to refuse the boot over.
    """
    direct = config.get("api_key")
    if direct:
        return str(direct)
    env_name = config.get("api_key_env")
    if env_name:
        key = read_key_variable(str(env_name))
        if key:
            return key
        return _resolve_api_key(config, provider_name)
    return LOCAL_PLACEHOLDER_BEARER


def _resolve_xai_credential(config: dict[str, Any]) -> "str | object":
    """Resolve the xAI bearer, preferring a SuperGrok OAuth token over a key.

    Precedence:
      1. A direct ``config["api_key"]`` (explicit/test override) — static str.
      2. SuperGrok OAuth, if the user has logged in — a *callable* resolved per
         request (the token refreshes mid-session, so it must not be frozen at
         construction). The callable falls back to ``XAI_API_KEY`` if an OAuth
         refresh ever fails, so an outage degrades to the key instead of a hard
         failure.
      3. Otherwise the normal env-var key path (raises if unset).
    """
    from prometheus.providers import xai_oauth

    direct = config.get("api_key", "")
    if direct:
        return direct

    if xai_oauth.is_logged_in():
        env_name = config.get("api_key_env", "") or CLOUD_DEFAULTS["xai"]["default_env"]

        def _bearer() -> str | None:
            token = xai_oauth.get_access_token()
            if token:
                return token
            log.warning("xAI OAuth token unavailable — falling back to %s", env_name)
            return os.environ.get(env_name, "") or None

        return _bearer

    return _resolve_api_key(config, "xai")


def provider_class_supports_vision(provider_name: str) -> bool:
    """Can this provider's code express an image, WITHOUT building one?

    Reads the class attribute, so there is exactly one source of truth for
    "can we serialise a picture to this wire format" — the same attribute the
    provider itself declares. Deliberately not `ProviderRegistry.create(...)`:
    the capability question is asked at upload time, and instantiating a
    provider to answer it would open HTTP clients and resolve credentials for a
    turn that may never run.

    Unknown provider → False. Absence-is-not-permission, same posture as the
    catalog's `vision` flag.
    """
    if provider_name == "anthropic":
        from prometheus.providers.anthropic import AnthropicProvider

        return bool(AnthropicProvider.supports_vision)
    # Phase 2: the OpenAI-compatible builder can now express an image (`image_url`),
    # so every provider it serves is CAPABLE. Capable is not permitted — whether a
    # particular configured model actually takes pictures is the preset's declared
    # `vision` flag, and the gate requires both. This answers only "can our code put
    # a picture on this wire", which is a property of the class, not of the model.
    if provider_name in _OPENAI_COMPAT_PROVIDERS:
        return True
    # llama_cpp / ollama / lm_studio / vllm serialise through the SAME builder
    # (`image_url`, the shape
    # llama-server's multimodal endpoint takes — verified live against a Qwen3.8-27B
    # + mmproj server 2026-09-02). Capable, not permitted: whether the served model
    # can actually see is the instance's DETECTED `supports_vision` (the mmproj
    # probe), which is `provider_supports_vision` below. Until this line they were
    # False here while the daemon logged "Vision: enabled" — a capability the
    # system had detected, asserted away by a constant (#387).
    if provider_name in _LOCAL_PROVIDERS:
        return True
    # Unknown providers are False by the same absence rule.
    return False


def provider_supports_vision(provider: object | None) -> bool:
    """Can THIS provider instance take an image on the next turn?

    The instance-level question, for a provider that already exists (the boot
    primary). `supports_vision` on an instance is the one attribute every
    provider maintains for exactly this: declared for anthropic and the
    OpenAI-compatible presets, DETECTED for llama_cpp (`/props` modalities at
    boot). Reading it here means the gate, the catalog and the boot log all
    answer from the same attribute — none of them may carry a literal.

    None / an object without the attribute → False (absence-is-not-permission).
    """
    return bool(getattr(provider, "supports_vision", False))


async def provider_cannot_see(provider: object | None) -> bool:
    """Is it KNOWN that this provider's model takes no pictures? False when nobody has said."""
    if getattr(provider, "can_see", None) is not False or provider_supports_vision(provider):
        return False
    return (await provider.can_see_now()) is False  # type: ignore[union-attr]


class ProviderRegistry:
    """Create providers from prometheus.yaml config."""

    @staticmethod
    def create(config: dict[str, Any]) -> ModelProvider:
        """Create a ModelProvider from the model config section.

        Example config::

            model:
              provider: "openai"
              api_key_env: "OPENAI_API_KEY"
              model: "gpt-4o"
        """
        from prometheus.providers.thinking import setting_from_config, written_setting

        provider_name = config.get("provider", "llama_cpp")
        defaults = _provider_defaults(provider_name)

        if provider_name in _OPENAI_COMPAT_PROVIDERS | _LOCAL_OPENAI_COMPAT_PROVIDERS:
            if provider_name == "tensorfold":
                from prometheus.providers.tensorfold import TensorFoldProvider as compat_cls
            else:
                from prometheus.providers.openai_compat import OpenAICompatProvider as compat_cls

            if provider_name in _LOCAL_OPENAI_COMPAT_PROVIDERS:
                api_key: "str | object" = _resolve_local_bearer(config, provider_name)
            elif provider_name == "xai":
                api_key = _resolve_xai_credential(config)
            else:
                api_key = _resolve_api_key(config, provider_name)
            client = compat_cls(
                # The preset's DECLARED vision flag, carried from the catalog. Absent
                # means False — a preset that says nothing is text-only until proven
                # otherwise, the same posture /api/models serves to clients. Passed as absent,
                # not as False: `vision: false` is the owner saying the model cannot see.
                vision=config.get("vision"),
                base_url=_resolve_base_url(config, provider_name),
                api_key=api_key,
                model=config.get("model", defaults.get("model", "")),
                route_max_tokens=config.get("max_tokens"),
                timeout=config.get("timeout", 120.0),
                # The registry is the only place that still knows which
                # service this is; the provider instance cannot infer it.
                provider_name=provider_name,
            )
            if provider_name in _LOCAL_OPENAI_COMPAT_PROVIDERS:
                setting = setting_from_config(config)
                # The old line never did anything here. At a public address it still doesn't (_may_be_asked; doctor says so).
                client.configured_thinking = setting if client.is_own_server() else written_setting(config)
            return client

        if provider_name == "anthropic":
            from prometheus.providers.anthropic import AnthropicProvider

            api_key = _resolve_api_key(config, provider_name)
            kwargs: dict[str, Any] = {
                "api_key": api_key,
                "model": config.get(
                    "model", defaults.get("model", CLAUDE_RUNTIME_DEFAULT)
                ),
                "timeout": config.get("timeout", 120.0),
                "prompt_caching": config.get("prompt_caching", True),
            }
            # base_url was previously dropped here entirely — AnthropicProvider
            # has always accepted it, but the factory never passed it, so an
            # Anthropic-compatible third-party endpoint was unreachable by
            # config. Only forwarded when actually set, so the default path
            # keeps AnthropicProvider's own constant.
            #
            # Caveat for third-party shims: the provider appends "/messages" to
            # whatever it is given unless the value already ends in it, so a
            # base of ".../apps/anthropic" becomes ".../apps/anthropic/messages"
            # — pass ".../apps/anthropic/v1" if the shim expects /v1/messages.
            # Headers stay Anthropic's (x-api-key, anthropic-version, and the
            # prompt-caching beta when enabled); a shim that rejects those needs
            # provider-side work, not just this passthrough.
            anthropic_base = _resolve_base_url(config, provider_name)
            if anthropic_base:
                kwargs["base_url"] = anthropic_base
            return AnthropicProvider(**kwargs)

        if provider_name == "llama_cpp":
            from prometheus.providers.llama_cpp import LlamaCppProvider

            llama = LlamaCppProvider(
                base_url=config.get("base_url", "http://localhost:8080"),
                timeout=config.get("timeout", 120.0),
                # Defaults to True. The model.suppress_thinking key gates the
                # chat_template_kwargs injection that prevents gemma/qwen from
                # burning their token budgets on a thought channel and emitting
                # empty content (briefing, memory extractor, tool calls).
                suppress_thinking=config.get("suppress_thinking", True),
                api_key=_resolve_optional_key(config),
            )
            # The old setting keeps its exact old meaning here, so only the new one is read.
            llama.configured_thinking = written_setting(config)
            return llama

        if provider_name == "ollama":
            from prometheus.providers.ollama import OllamaProvider

            ollama = OllamaProvider(
                base_url=config.get("base_url", "http://localhost:11434"),
                timeout=config.get("timeout", 120.0),
            )
            ollama.configured_thinking = setting_from_config(config)
            return ollama

        if provider_name == "stub":
            from prometheus.providers.stub import StubProvider

            return StubProvider(
                base_url=config.get("base_url", "http://localhost:8080"),
                timeout=config.get("timeout", 120.0),
            )

        raise ValueError(
            f"Unknown provider: {provider_name!r}. "
            f"Valid providers: {', '.join(ProviderRegistry.list_providers())}"
        )

    @staticmethod
    def is_cloud(provider_name: str) -> bool:
        """Return True if the provider is a cloud API (costs money)."""
        return provider_name in _OPENAI_COMPAT_PROVIDERS | {"anthropic"}

    @staticmethod
    def list_providers() -> list[str]:
        """Return all supported provider names."""
        return [
            "llama_cpp", "ollama", "lm_studio", "vllm", "tensorfold", "openai_compatible", "stub", "openai",
            "anthropic", "gemini", "xai", "deepseek", "kimi", "glm", "mimo",
            "qwen", "openrouter", "huggingface",
        ]
