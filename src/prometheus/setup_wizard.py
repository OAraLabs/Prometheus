"""First-run setup wizard for Prometheus (the RICH path).

Walks the user through identity generation, provider selection, gateway
configuration, directory creation, config writing, and a smoke test.

Usage:
    oara setup            # canonical entry point (Onboarding Phase 0)
    oara setup --fast     # quick probe→yaml path (prometheus.cli.init)

``oara --setup`` remains a thin forwarding alias.

Dead-end rule (Phase 0, item 5): no path in this wizard may write a
config that is known to be broken. When no server answers, the user is
offered a remote URL, a cloud provider (key persisted to the env file),
or install instructions and a clean exit.
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Any

import httpx
import yaml

from prometheus.config.paths import get_config_dir, get_wiki_root
from prometheus.providers.anthropic_models import CLAUDE_SETUP_DEFAULT
from prometheus.providers.registry import CLOUD_DEFAULTS, ProviderRegistry, provider_base_url
from prometheus.web.bind import FRESH_INSTALL_BIND

import logging

log = logging.getLogger(__name__)

# Config file lives in the repo's config/ directory (checkout installs).
_REPO_CONFIG = Path(__file__).resolve().parents[2] / "config" / "prometheus.yaml"


def _config_target() -> Path:
    """Where the wizard writes prometheus.yaml.

    Checkout installs keep the historical repo-local ``config/`` target;
    pip installs (no ``config/`` directory next to the package) write to
    the user config dir — the second entry in the documented search
    order, so the daemon finds it without flags.
    """
    if _REPO_CONFIG.parent.is_dir():
        return _REPO_CONFIG
    return get_config_dir() / "prometheus.yaml"

# Cloud provider model choices: (model_id, label, pricing)
#
# THE PRICES HERE ARE RE-TYPED FROM cost.py's PRICING, and the model ids must
# be selectable from PRESET_MODEL_CHOICES — both are asserted by
# tests/test_model_catalog_consistency.py. Before that test existed this table
# offered `claude-sonnet-4-6`, which the Models tab could not select, and had
# no Qwen entry at all despite cli/init.py having one.
CLOUD_PROVIDER_MODELS: dict[str, list[tuple[str, str, str]]] = {
    "openai": [
        ("gpt-5.6-luna", "Fast + cheap", "$0.20/$1.20 per 1M tokens"),
        ("gpt-5.6-terra", "Balanced", "$2/$12 per 1M tokens"),
        # OpenAI: "GPT-6 Astra ... support Chat Completions, but tool calling
        # requires Responses", and Prometheus speaks Chat Completions.
        ("gpt-6-astra", "Flagship; no tool calls", "$10/$50 per 1M tokens"),
    ],
    "anthropic": [
        ("claude-sonnet-5-5", "Best value", "$2/$10 per 1M tokens"),
        ("claude-opus-5-5", "Flagship", "$4/$20 per 1M tokens"),
        ("claude-haiku-5-5", "Fast + cheap", "$0.10/$0.50 per 1M tokens"),  # $0.50/$2.50 past a 100K prompt
        # The 5.6 models (Anthropic's model pages, read 2027-01-01). Opus 5.6 answers every request with a 400
        # unless the account has 30-day data retention.
        ("claude-sonnet-5-6", "Newest Sonnet", "$2/$10 per 1M tokens"),
        ("claude-opus-5-6", "Newest flagship; needs 30-day data retention", "$4/$20 per 1M tokens"),
    ],
    "gemini": [
        ("gemini-3.5-flash-lite", "Fast + cheap", "$0.30/$2.50 per 1M tokens"),
        ("gemini-3.8-flash", "Best quality", "$1.50/$7.50 per 1M tokens"),  # from 2027-01-01 (models page)
    ],
    "xai": [
        # Exact names only, matching PRESET_MODEL_CHOICES: the alias names ("grok-3", "grok-4", "grok-4-latest") are
        # silently served as grok-4.3 on the SuperGrok OAuth surface (probed 2026-07-10 and 2026-12-02), so offering
        # them would be offering models the user does not actually get. grok-3-mini was removed in #533 for that
        # reason. Both names below were served as themselves (probed 2026-12-02). Prices: docs.x.ai model pages,
        # read 2026-12-02 (under 200K prompt tokens; $4/$12 from 200K).
        ("grok-4.7", "Flagship", "$2/$6 per 1M tokens"),
        ("grok-4.5", "Previous flagship", "$2/$6 per 1M tokens"),
    ],
    # -- CLOUD EXPANSION (2026-07), prices refreshed 2026-09-21 --
    "deepseek": [
        # `deepseek-flash` is the current name; `deepseek-v4-flash` still works
        # as a legacy alias. Prices are the PEAK, cache-miss rates — off-peak
        # (UTC 16:30-00:30) is roughly half.
        ("deepseek-flash", "Fast + cheap", "$0.30/$1.20 per 1M tokens"),
        ("deepseek-v4-pro", "Reasoning flagship", "$1.32/$3.96 per 1M tokens"),
    ],
    "kimi": [
        ("kimi-k2.6", "Flagship", "$0.95/$4 per 1M tokens"),
    ],
    "glm": [
        ("glm-5.3", "Flagship", "$1.40/$4.40 per 1M tokens"),
        ("glm-5.4", "Newest; always thinks", "$1.40/$4.40 per 1M tokens"),  # docs.z.ai pricing, read 2027-01-01
        ("glm-5.3-flash", "Fast + cheap", "$0.15/$0.50 per 1M tokens"),
    ],
    "mimo": [
        # mimo-v2.5-pro and mimo-v2.5 stopped working 2026-10-21 10:00 Beijing time.
        # Xiaomi names mimo-v2.6-pro as v2.5-pro's replacement (routed there from
        # 2026-10-14; deprecation page, read 2027-01-01).
        ("mimo-v2.6-pro", "Flagship", "$0.435/$0.87 per 1M tokens"),
        ("mimo-v2.6-flash", "Fast + cheap", "$0.14/$0.28 per 1M tokens"),
    ],
    "qwen": [
        # International pay-as-you-go endpoint. The Alibaba subscription plans
        # are different hosts with different keys and are NOT configured here.
        # qwen4-max and qwen3.8-flash: Alibaba's model-pricing page, read 2027-01-01. The first row is setup's
        # default.
        ("qwen4-max", "Flagship", "$1.50/$4.50 per 1M tokens"),
        ("qwen3.8-max", "Previous flagship", "$2/$6 per 1M tokens"),
        ("qwen3.8-flash", "Fast + cheap", "$0.15/$0.47 per 1M tokens"),
    ],
}

CLOUD_DEFAULT_ENV_VARS: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "xai": "XAI_API_KEY",
    # CLOUD EXPANSION (2026-07)
    "deepseek": "DEEPSEEK_API_KEY",
    "kimi": "MOONSHOT_API_KEY",
    "glm": "ZAI_API_KEY",
    "mimo": "MIMO_API_KEY",
    # Deliberately NOT DASHSCOPE_API_KEY — that is the WAN image backend's var,
    # on a different host. See providers/registry.py CLOUD_DEFAULTS["qwen"].
    "qwen": "QWEN_API_KEY",
}

# Effective context limits per provider for sane defaults
PROVIDER_EFFECTIVE_LIMITS: dict[str, int] = {
    "llama_cpp": 24000,
    "ollama": 24000,
    "openai": 64000,
    "gemini": 64000,
    "xai": 64000,
    "anthropic": 100000,
    # CLOUD EXPANSION (2026-07): all four advertise huge windows (deepseek/
    # glm/mimo ~1M, kimi 256K) — the conservative 64000 default keeps
    # request cost sane; raise context.effective_limit deliberately.
    "deepseek": 64000,
    "kimi": 64000,
    "glm": 64000,
    "mimo": 64000,
    "qwen": 64000,
}


def _input(prompt: str, default: str = "") -> str:
    """Read a line from stdin with an optional default."""
    suffix = f" [{default}]" if default else ""
    try:
        value = input(f"{prompt}{suffix}: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nSetup cancelled.")
        sys.exit(1)
    return value or default


def _ask_choice(prompt: str, options: list[str], default: int = 1) -> int:
    """Present numbered options and return the 1-based choice."""
    print(f"\n{prompt}\n")
    for i, opt in enumerate(options, 1):
        print(f"  {i}. {opt}")
    raw = _input("\nChoice", str(default))
    try:
        choice = int(raw)
        if 1 <= choice <= len(options):
            return choice
    except ValueError:
        pass
    print(f"Invalid choice, using default ({default}).")
    return default


class SetupWizard:
    """Interactive first-run setup. Runs once, creates config, validates."""

    def __init__(self, gateway_only: bool = False) -> None:
        self._gateway_only = gateway_only
        # Set when the config file EXISTS but could not be parsed. Distinct
        # from "no config": one means start fresh, the other means STOP, and
        # collapsing them costs the operator a working config. See
        # _refuse_unreadable_config.
        self._unreadable_config: tuple[Path, Exception] | None = None
        # True once the operator has explicitly chosen to proceed past an
        # unreadable config (with a backup taken), so the second
        # _load_existing_config call in _write_config does not re-refuse.
        self._unreadable_acknowledged = False
        self._provider: str = "llama_cpp"
        self._base_url: str = "http://localhost:8080"
        self._model_name: str = ""
        self._api_key_env: str = ""
        # SPRINT G3: which gateways the user enabled (any subset of
        # {"telegram", "slack", "discord"}; empty = CLI only).
        self._gateways: set[str] = set()
        self._telegram_token: str = ""
        self._telegram_chat_ids: list[int] = []
        self._telegram_bot_name: str = ""
        self._slack_bot_token: str = ""
        self._slack_app_token: str = ""
        self._slack_channels: list[str] = []
        self._slack_workspace: str = ""
        self._discord_token: str = ""
        self._discord_guild_ids: list[int] = []
        self._discord_bot_name: str = ""
        # The owner per gateway (gateway trust): the only person there who approves tool calls or teaches.
        self._telegram_owner_ids: list[int] = []
        self._slack_owner_user_ids: list[str] = []
        self._discord_owner_user_ids: list[int] = []

    @property
    def _config_path(self) -> Path:
        """Resolved lazily so tests can monkeypatch ``_REPO_CONFIG``."""
        return _config_target()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self) -> bool:
        """Run the full wizard. Returns True if setup succeeded."""
        existing = self._load_existing_config()

        # A config that exists but will not parse is NOT a missing config.
        # Everything below this line can write to that path, so the refusal
        # comes first — before the banner, before any prompt, before any
        # directory is created.
        if self._unreadable_config is not None:
            if not self._handle_unreadable_config():
                return False
            existing = None

        # Auto-detect Hermes/OpenClaw before setup
        if not existing and not self._gateway_only:
            self._offer_migration()

        if existing and not self._gateway_only:
            action = self._ask_rerun()
            if action == 4:
                print("Cancelled.")
                return False
            if action == 2:
                self._gateway_only = False
                self._prefill_from(existing)
                self._step_provider()
                self._merge_and_write(existing)
                return self._run_smoke_test()
            if action == 3:
                self._gateway_only = True
                self._prefill_from(existing)

        self._print_banner()

        # Identity setup — generate SOUL.md, AGENTS.md from templates
        if not self._gateway_only:
            self._setup_identity()

        if not self._gateway_only:
            if not self._check_prerequisites():
                return False
            self._step_provider()

        self._step_gateway()
        self._create_directories()

        if self._gateway_only and existing:
            self._merge_and_write(existing)
        else:
            self._write_config()

        passed = True
        if not self._gateway_only:
            passed = self._run_smoke_test()
            self._check_vision_hint()

        self._print_summary(passed)
        return passed

    # ------------------------------------------------------------------
    # Banner + prerequisites
    # ------------------------------------------------------------------

    def _print_banner(self) -> None:
        GREEN = "\033[32m"
        RESET = "\033[0m"
        print(f"""
{GREEN}    ╔══════════════════════════════════════════════════════╗
    ║                                                      ║
    ║   🔥 P R O M E T H E U S                            ║
    ║                                                      ║
    ║      Sovereign AI Agent Harness                      ║
    ║      95 skills • 37 tools • Infinite potential       ║
    ║                                                      ║
    ║   "The model is the agent. The code is the harness." ║
    ║                                                      ║
    ╚══════════════════════════════════════════════════════╝{RESET}
""")

    def _check_prerequisites(self) -> bool:
        print("Checking prerequisites...")

        # Python version
        vi = sys.version_info
        if vi < (3, 11):
            print(f"  x Python {vi.major}.{vi.minor}.{vi.micro} — need 3.11+")
            print("\nPlease upgrade Python and try again.")
            return False
        print(f"  + Python {vi.major}.{vi.minor}.{vi.micro}")

        # Key dependencies
        missing: list[str] = []
        for mod in ("yaml", "httpx"):
            try:
                __import__(mod)
            except ImportError:
                missing.append(mod)

        if missing:
            print(f"  x Missing packages: {', '.join(missing)}")
            print('\n  Run: pip install -e ".[dev]"')
            return False
        print("  + All core dependencies installed")

        # Config dir
        config_dir = get_config_dir()
        print(f"  + Config directory: {config_dir}")
        print()
        return True

    # ------------------------------------------------------------------
    # Step 2: Model provider
    # ------------------------------------------------------------------

    def _step_provider(self) -> None:
        choice = _ask_choice(
            "Where is your LLM?",
            [
                "Local — llama.cpp (recommended for sovereignty)",
                "Local — Ollama",
                "Cloud — OpenAI (GPT-5.6 Luna, GPT-6 Astra)",
                "Cloud — Anthropic (Claude Sonnet, Opus and Haiku 5.5; Sonnet and Opus 5.6)",
                "Cloud — Google Gemini (Flash, Pro)",
                "Cloud — xAI (Grok)",
                "Cloud — DeepSeek (Flash, V4 Pro)",
                "Cloud — Kimi / Moonshot (K2.6)",
                "Cloud — GLM / Z.ai (GLM-5.3)",
                "Cloud — MiMo / Xiaomi (V2.6 Pro, V2.6 Flash)",
                "Cloud — Qwen / Alibaba (4 Max, 3.8 Max, 3.8 Flash)",
                "I don't have one running yet",
            ],
            default=1,
        )

        if choice == 12:
            # Dead-end fix (Phase 0, item 5): don't just print help and
            # bail — offer the same recovery menu as a failed connection.
            self._no_server_menu()
            return

        # Cloud providers
        cloud_map = {
            3: "openai", 4: "anthropic", 5: "gemini", 6: "xai",
            7: "deepseek", 8: "kimi", 9: "glm", 10: "mimo", 11: "qwen",
        }
        if choice in cloud_map:
            self._step_cloud_provider(cloud_map[choice])
            return

        # Local providers
        self._provider = "llama_cpp" if choice == 1 else "ollama"
        default_url = (
            "http://localhost:8080" if choice == 1 else "http://localhost:11434"
        )

        while True:
            url = _input("\nEnter the URL", default_url)
            url = provider_base_url(self._provider, url)
            print(f"\n  Testing connection to {url}...")

            model = self._test_provider(url)
            if model is not None:
                print("  + Connected")
                if model:
                    print(f"  Detected model: {model}")
                    self._model_name = model
                self._base_url = url
                return

            print(f"  x Could not connect to {url}")
            print("    - Is the server running?")
            print("    - Is the URL correct?")
            print("    - If remote, use the full URL (e.g., http://192.168.1.100:8080)")

            retry = _input("\nTry a different URL? [y/N]", "N")
            if retry.lower() != "y":
                # Dead-end fix (Phase 0, item 5): never save a config
                # pointing at a server that just failed the probe.
                self._no_server_menu()
                return

    def _no_server_menu(self) -> None:
        """Recovery menu when no working inference server is available.

        Offers (a) a remote URL, (b) a cloud provider with the key
        persisted to the env file, or (c) install instructions + a clean
        exit. Guarantees the wizard never proceeds with a base_url that
        is known to be dead.
        """
        while True:
            choice = _ask_choice(
                "No working inference server. What now?",
                [
                    "Point Prometheus at a remote server URL",
                    "Use a cloud provider (OpenAI / Anthropic / Gemini / xAI / "
                    "DeepSeek / Kimi / GLM / MiMo / Qwen)",
                    "Show install instructions for a local server and exit",
                ],
                default=3,
            )
            if choice == 1:
                url = provider_base_url(self._provider, _input("\nRemote server URL (e.g. http://gpu-box:8080)"))
                if not url:
                    continue
                print(f"\n  Testing connection to {url}...")
                model = self._test_provider(url)
                if model is None and self._provider != "ollama":
                    # A remote box might be Ollama even if the user picked
                    # llama.cpp earlier — probe the Ollama endpoint too.
                    prev = self._provider
                    self._provider = "ollama"
                    model = self._test_provider(url)
                    if model is None:
                        self._provider = prev
                if model is not None:
                    print("  + Connected")
                    if model:
                        print(f"  Detected model: {model}")
                        self._model_name = model
                    self._base_url = url
                    return
                print(f"  x {url} did not respond.")
                continue
            if choice == 2:
                cloud = _ask_choice(
                    "Which cloud provider?",
                    [
                        "OpenAI", "Anthropic", "Google Gemini", "xAI",
                        "DeepSeek", "Kimi (Moonshot)", "GLM (Z.ai)",
                        "MiMo (Xiaomi)", "Qwen (Alibaba)",
                    ],
                    default=2,
                )
                provider = {
                    1: "openai", 2: "anthropic", 3: "gemini", 4: "xai",
                    5: "deepseek", 6: "kimi", 7: "glm", 8: "mimo", 9: "qwen",
                }[cloud]
                self._step_cloud_provider(provider)
                return
            self._print_no_model_help()
            print("Nothing was configured — no config written for a server "
                  "that isn't there.")
            sys.exit(0)

    def _step_cloud_provider(self, provider: str) -> None:
        """Collect cloud provider config: API key, model, smoke test."""
        import os

        self._provider = provider
        default_env = CLOUD_DEFAULT_ENV_VARS[provider]

        print(f"\nEnter your API key, or press Enter to use env var ${default_env}:")
        key_input = _input("API key", default_env)

        if key_input == default_env or not key_input:
            # Use env var
            self._api_key_env = default_env
            api_key = os.environ.get(default_env, "")
            if not api_key:
                print(f"\n  ! ${default_env} is not set.")
                print(f"  Set it with: export {default_env}=your-key-here")
                print(f"  Config will reference ${default_env}.\n")
        elif len(key_input) > 20:
            # They pasted a raw key — persist it to the env file (the one
            # `oara daemon` and the systemd unit load), never the yaml.
            from prometheus.config.env_file import EnvValueError, get_env_file_path, set_env_value

            self._api_key_env = default_env
            api_key = key_input
            try:
                env_path = set_env_value(default_env, key_input, get_env_file_path())
            except EnvValueError as exc:
                # Not saved: the config still references the variable, as when Enter is pressed.
                print(f"\n  ! Not saved: {exc}. Paste the key alone, on one line, or set ${default_env}.\n")
                api_key = os.environ.get(default_env, "")
            else:
                print(f"\n  + Key saved to {env_path} (as {default_env}).")
                print(f"  Config will reference ${default_env}, not store the key.\n")
                os.environ[default_env] = key_input  # set for the smoke test
        else:
            # Custom env var name
            self._api_key_env = key_input
            api_key = os.environ.get(key_input, "")

        # Model selection
        models = CLOUD_PROVIDER_MODELS[provider]
        print("\nWhich model?")
        for i, (name, desc, price) in enumerate(models, 1):
            print(f"  {i}. {name} ({desc}, {price})")
        raw = _input("Choice", "1")
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(models):
                self._model_name = models[idx][0]
            else:
                self._model_name = models[0][0]
        except ValueError:
            self._model_name = models[0][0]

        # Set base_url from defaults (cloud providers don't need user input)
        defaults = CLOUD_DEFAULTS.get(provider, {})
        self._base_url = defaults.get("base_url", "")

    def _test_provider(self, url: str) -> str | None:
        """Test connection to provider. Returns model name or None on failure."""
        # Try /v1/models (works for llama.cpp and Ollama OpenAI-compat)
        try:
            resp = httpx.get(f"{url}/v1/models", timeout=10.0)
            resp.raise_for_status()
            models = resp.json().get("data", [])
            if models:
                return models[0].get("id", "")
            return ""
        except Exception:
            pass

        # Try Ollama /api/tags
        if self._provider == "ollama":
            try:
                resp = httpx.get(f"{url}/api/tags", timeout=10.0)
                resp.raise_for_status()
                models = resp.json().get("models", [])
                if models:
                    return models[0].get("name", "")
                return ""
            except Exception:
                pass

        return None

    def _print_no_model_help(self) -> None:
        print(
            """
No problem. Here are your options:

  Local (free, sovereign):
    llama.cpp:
      git clone https://github.com/ggerganov/llama.cpp.git
      cd llama.cpp && make LLAMA_CUDA=1 -j$(nproc)
      ./llama-server -m models/your-model.gguf -c 32768 -ngl 99 --port 8080

    Ollama:
      curl -fsSL https://ollama.com/install.sh | sh
      ollama run qwen3.5:32b

  Cloud (API key required):
    export OPENAI_API_KEY=sk-...       # OpenAI
    export ANTHROPIC_API_KEY=sk-ant-...  # Anthropic
    export GEMINI_API_KEY=...          # Google Gemini
    export XAI_API_KEY=...             # xAI Grok

Run this wizard again after you're ready:
  oara setup
"""
        )

    # ------------------------------------------------------------------
    # Step 3: Gateway
    # ------------------------------------------------------------------

    def _step_gateway(self) -> None:
        # SPRINT G3: per-gateway enable loop — each of Telegram, Slack and
        # Discord is a first-class y/N question. All-default (N,N,N) = CLI
        # only, exactly like the old menu's default.
        print("\nHow do you want to talk to Prometheus?")
        print("\n  Enable any of the messaging gateways below — or none, for"
              "\n  CLI only. You can add or change gateways any time with:"
              "\n    oara setup --gateway-only")

        # Telegram — a prefilled (rerun) gateway defaults to staying enabled.
        if self._ask_enable("Telegram", "telegram" in self._gateways):
            self._setup_telegram()
        else:
            self._telegram_token = ""
            self._telegram_chat_ids = []

        # Slack
        if self._ask_enable("Slack", "slack" in self._gateways):
            self._setup_slack()
        else:
            self._slack_bot_token = ""
            self._slack_app_token = ""
            self._slack_channels = []

        # Discord
        if self._ask_enable("Discord", "discord" in self._gateways):
            self._setup_discord()
        else:
            self._discord_token = ""
            self._discord_guild_ids = []

        # Only gateways that actually got working credentials count.
        self._gateways = set()
        if self._telegram_token:
            self._gateways.add("telegram")
        if self._slack_bot_token and self._slack_app_token:
            self._gateways.add("slack")
        if self._discord_token:
            self._gateways.add("discord")
        if not self._gateways:
            print(
                "\n  Got it — CLI mode. Add a gateway later with:"
                "\n    oara setup --gateway-only"
            )

    @staticmethod
    def _ask_enable(name: str, currently_enabled: bool) -> bool:
        """One `Enable <gateway>? [y/N]` question (default Y on a rerun
        where that gateway is already configured)."""
        default = "Y" if currently_enabled else "N"
        hint = "[Y/n]" if currently_enabled else "[y/N]"
        answer = _input(f"\nEnable {name}? {hint}", default)
        return answer.lower() == "y"

    def _setup_telegram(self) -> None:
        """Collect and validate Telegram bot token."""
        prompt = "\nEnter your Telegram bot token (from @BotFather)"
        if self._telegram_token:
            prompt += " — Enter keeps the current one"
        token = _input(prompt)
        if not token:
            if self._telegram_token:
                print("  Keeping the current Telegram token.")
                return
            print("  No token provided. Skipping Telegram.")
            return

        print("  Testing token...")
        bot_name = self._test_telegram_token(token)
        if bot_name:
            print(f"  + Bot connected: @{bot_name}")
            self._telegram_token = token
            self._telegram_bot_name = bot_name
        else:
            print("  x Invalid token or could not reach Telegram API.")
            keep = _input("Save this token anyway? [y/N]", "N")
            if keep.lower() == "y":
                self._telegram_token = token
            else:
                print("  Skipping Telegram.")
                return

        # The allowlist. NOT optional, and the prompt used to say it was:
        # "Leave blank to allow all users" described behaviour that stopped
        # being true when the daemon started REFUSING an empty allowlist
        # (daemon.telegram_gateway_decision). Blank no longer opens the bot
        # to the world — it produces a Telegram block that is written, looks
        # configured in the summary, and whose gateway never starts. So the
        # prompt asks, explains, and re-asks once rather than describing an
        # outcome the daemon will not deliver.
        print(
            "\n  Your Telegram chat ID (required — the gateway will not start"
            "\n  without it; an empty allowlist would expose an agent with"
            "\n  shell access to anyone who finds the bot)."
            "\n  Send /start to your bot, then find your ID with @userinfobot."
        )
        for attempt in (1, 2):
            chat_id_str = _input("Chat ID", "").strip()
            if not chat_id_str:
                if attempt == 1:
                    print("  A chat ID is required to run the Telegram gateway.")
                    continue
                break
            try:
                self._telegram_chat_ids = [int(chat_id_str)]
                break
            except ValueError:
                print(f"  {chat_id_str!r} is not a number — a chat ID is all digits "
                      f"(it may start with '-' for a group).")
                if attempt == 2:
                    break
        if self._telegram_chat_ids and self._telegram_chat_ids[0] < 0:
            # A group: its id is not a person, so ask who the owner is.
            print(
                "\n  That is a group chat. Everyone in it can chat with Prometheus,"
                "\n  but only the owner can approve tool calls or teach it."
                "\n  Your own Telegram user ID (find it with @userinfobot):"
            )
            owner_str = _input("Your user ID", "").strip()
            try:
                self._telegram_owner_ids = [int(owner_str)] if owner_str else []
            except ValueError:
                self._telegram_owner_ids = []
            if not self._telegram_owner_ids:
                print("  ! No owner: nobody on Telegram will be able to approve tool calls."
                      "\n    Add your id to gateway.owner_user_ids later, or re-run setup.")
        if not self._telegram_chat_ids:
            print(
                "  ! No chat ID. The token is saved and gateway.telegram_enabled\n"
                "    stays on, but the daemon will REFUSE to start the Telegram\n"
                "    gateway and say so at boot. Add your id to\n"
                "    gateway.allowed_chat_ids in prometheus.yaml, or re-run setup."
            )

    def _setup_slack(self) -> None:
        """Collect and validate Slack bot + app tokens."""
        print(
            "\n  Slack setup requires two tokens from https://api.slack.com/apps"
            "\n"
            "\n  1. Create a new Slack App (From Scratch)"
            "\n  2. Add Bot Token Scopes: chat:write, app_mentions:read,"
            "\n     im:history, im:read, im:write, channels:history, commands"
            "\n  3. Enable Socket Mode (Settings > Socket Mode > Enable)"
            "\n  4. Install App to your workspace"
            "\n  5. Copy both tokens:"
        )
        prompt = "\nBot Token (xoxb-...)"
        if self._slack_bot_token and self._slack_app_token:
            prompt += " — Enter keeps the current tokens"
        bot_token = _input(prompt)
        if not bot_token:
            if self._slack_bot_token and self._slack_app_token:
                print("  Keeping the current Slack tokens.")
                return
            print("  No bot token provided. Skipping Slack.")
            return

        app_token = _input("App Token (xapp-...)")
        if not app_token:
            print("  No app token provided. Skipping Slack.")
            return

        print("  Testing connection...")
        workspace = self._test_slack_token(bot_token)
        if workspace:
            print(f"  + Connected to workspace: {workspace}")
            self._slack_bot_token = bot_token
            self._slack_app_token = app_token
            self._slack_workspace = workspace
        else:
            print("  x Invalid token or could not reach Slack API.")
            keep = _input("Save these tokens anyway? [y/N]", "N")
            if keep.lower() == "y":
                self._slack_bot_token = bot_token
                self._slack_app_token = app_token
            else:
                print("  Skipping Slack.")
                return

        # Optional: restrict to channels
        print(
            "\n  Optional: Restrict to specific channels?"
            "\n  Enter channel IDs separated by commas, or leave blank for all."
        )
        channels_str = _input("Channels", "")
        if channels_str:
            self._slack_channels = [
                c.strip() for c in channels_str.split(",") if c.strip()
            ]

        print(
            "\n  Your Slack member ID (starts with U; your profile → ⋮ → Copy member ID)."
            "\n  You are the owner: the only person who can approve tool calls or"
            "\n  teach Prometheus from Slack. Others in the channel can still chat."
        )
        owner_str = _input("Member ID", "").strip()
        self._slack_owner_user_ids = [owner_str] if owner_str else []
        if not self._slack_owner_user_ids:
            print("  ! No owner: nobody on Slack will be able to approve tool calls."
                  "\n    Add your member ID to gateway.slack.owner_user_ids later.")

    def _setup_discord(self) -> None:
        """Collect and validate Discord bot token (SPRINT G3)."""
        print(
            "\n  Discord setup needs a bot token from the developer portal:"
            "\n"
            "\n  1. Create an app at https://discord.com/developers/applications"
            "\n     and add a Bot to it (Bot tab), then copy its token."
            "\n  2. Enable the Message Content Intent (Bot > Privileged Gateway Intents)."
            "\n  3. Invite it with the bot + applications.commands scopes"
            "\n     (OAuth2 > URL Generator)."
        )
        prompt = "\nBot token"
        if self._discord_token:
            prompt += " — Enter keeps the current one"
        token = _input(prompt)
        if not token:
            if self._discord_token:
                print("  Keeping the current Discord token.")
                return
            print("  No token provided. Skipping Discord.")
            return

        print("  Testing token...")
        bot_name = self._test_discord_token(token)
        if bot_name:
            print(f"  + Bot connected: {bot_name}")
            self._discord_token = token
            self._discord_bot_name = bot_name
        else:
            print("  x Invalid token or could not reach the Discord API.")
            keep = _input("Save this token anyway? [y/N]", "N")
            if keep.lower() == "y":
                self._discord_token = token
            else:
                print("  Skipping Discord.")
                return

        # Optional: whitelist guilds (servers). DMs are always allowed;
        # with no whitelist the bot is DMs-only (deliberately strict).
        print(
            "\n  Optional: whitelist Discord servers (guild IDs)?"
            "\n  Enter guild IDs separated by commas — messages in those"
            "\n  servers' channels are allowed, and slash commands register"
            "\n  instantly there. Leave blank for DMs-only."
        )
        guilds_str = _input("Guild IDs", "")
        if guilds_str:
            try:
                self._discord_guild_ids = [
                    int(g.strip()) for g in guilds_str.split(",") if g.strip()
                ]
            except ValueError:
                print("  Invalid guild ID list, skipping the whitelist (DMs-only).")

        print(
            "\n  Optional: your Discord user ID (Developer Mode on, then right-click"
            "\n  your name → Copy User ID). The owner is the only person who can"
            "\n  approve tool calls or teach Prometheus from Discord. Leave blank"
            "\n  to use the owner of the bot's Discord application."
        )
        owner_str = _input("Your user ID", "").strip()
        try:
            self._discord_owner_user_ids = [int(owner_str)] if owner_str else []
        except ValueError:
            print("  Not a Discord user ID; the bot application's owner will be used.")
            self._discord_owner_user_ids = []

    def _test_discord_token(self, token: str) -> str | None:
        """Test a Discord bot token via /users/@me. Returns bot name or None."""
        try:
            resp = httpx.get(
                "https://discord.com/api/v10/users/@me",
                headers={"Authorization": f"Bot {token}"},
                timeout=10.0,
            )
            resp.raise_for_status()
            return resp.json().get("username", "")
        except Exception:
            pass
        return None

    def _test_slack_token(self, bot_token: str) -> str | None:
        """Test a Slack bot token via auth.test. Returns workspace name or None."""
        try:
            resp = httpx.post(
                "https://slack.com/api/auth.test",
                headers={"Authorization": f"Bearer {bot_token}"},
                timeout=10.0,
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("ok"):
                return data.get("team", "")
        except Exception:
            pass
        return None

    def _test_telegram_token(self, token: str) -> str | None:
        """Test a Telegram bot token via getMe. Returns bot username or None."""
        try:
            resp = httpx.get(
                f"https://api.telegram.org/bot{token}/getMe", timeout=10.0
            )
            resp.raise_for_status()
            data = resp.json()
            if data.get("ok"):
                return data["result"].get("username", "")
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # Step 4: Create directories + write config
    # ------------------------------------------------------------------

    def _create_directories(self) -> None:
        print("\nCreating Prometheus data directories...")
        config_dir = get_config_dir()
        dirs = [
            config_dir / "workspace",
            get_wiki_root(),
            config_dir / "sentinel",
            config_dir / "skills",
            config_dir / "data",
            config_dir / "data" / "sessions",
            config_dir / "logs",
            config_dir / "cache",
        ]
        for d in dirs:
            d.mkdir(parents=True, exist_ok=True)
            print(f"  + {d}")

    def _write_config(self) -> None:
        """Write a fresh config, preserving defaults from the template."""
        print(f"\nWriting config to {self._config_path}...")

        # A NEW install listens on this machine only. A config that is already there is never
        # flipped (an unset web.bind means every interface, and a remote deployment depends on it),
        # so the bind is decided by whether the FILE existed, not by whether it had a bind.
        is_new_install = not self._config_path.exists()

        # Load template defaults
        base = self._load_existing_config() or {}

        # Update wizard-touched fields
        self._apply_wizard_fields(base)
        if is_new_install:
            base["web"]["bind"] = FRESH_INSTALL_BIND
            # A new install starts from {}, not the template: write its compactor switch, or there is none
            # (tests/test_fresh_install_compacts.py).
            base.setdefault("compaction", {"enabled": True})
            # A new app install asks before every shell command and file write (permissions/modes.py).
            from prometheus.permissions.modes import fresh_install_mode

            base.setdefault("security", {})["permission_mode"] = fresh_install_mode()

        self._save_config(base)

    def _merge_and_write(self, existing: dict[str, Any]) -> None:
        """Merge wizard fields into existing config."""
        print(f"\nUpdating config at {self._config_path}...")
        self._apply_wizard_fields(existing)
        self._save_config(existing)

    def _apply_wizard_fields(self, cfg: dict[str, Any]) -> None:
        """Apply wizard answers to the config dict."""
        # Onboarding Phase 0, item 2: the web bridge (Beacon dashboard +
        # REST/WS API) is ON in every config the wizard writes. The daemon
        # mints an API token on first start, so on-by-default is not
        # open-by-default. Existing explicit settings are preserved.
        web = cfg.setdefault("web", {})
        web.setdefault("enabled", True)
        web.setdefault("api_port", 8005)
        web.setdefault("ws_port", 8010)

        if not self._gateway_only:
            model = cfg.setdefault("model", {})
            model["provider"] = self._provider

            if ProviderRegistry.is_cloud(self._provider):
                # Cloud provider: store env var reference, remove base_url
                if self._api_key_env:
                    model["api_key_env"] = self._api_key_env
                model.pop("base_url", None)
                model.pop("fallback_url", None)
                model.pop("fallback_provider", None)
                # Set effective context limit for cloud
                context = cfg.setdefault("context", {})
                context["effective_limit"] = PROVIDER_EFFECTIVE_LIMITS.get(
                    self._provider, 64000
                )
            else:
                # Local provider: store URL
                model["base_url"] = self._base_url
                model.pop("api_key_env", None)

            if self._model_name:
                model["model"] = self._model_name

        gateway = cfg.setdefault("gateway", {})

        # SPRINT G3: the per-gateway loop is the WHOLE answer — a gateway
        # the user declined is explicitly disabled (its stale tokens, if
        # any, are left in place but inert).

        # Telegram (flat keys — the form the daemon reads first)
        if "telegram" in self._gateways:
            gateway["telegram_enabled"] = True
            gateway["telegram_token"] = self._telegram_token
            gateway["allowed_chat_ids"] = self._telegram_chat_ids
            if self._telegram_owner_ids:
                gateway["owner_user_ids"] = self._telegram_owner_ids
        else:
            gateway["telegram_enabled"] = False

        # Slack (flat keys — they win over the nested gateway.slack.* form
        # in the daemon's construction block)
        if "slack" in self._gateways:
            gateway["slack_enabled"] = True
            gateway["slack_bot_token"] = self._slack_bot_token
            gateway["slack_app_token"] = self._slack_app_token
            gateway["slack_channels"] = self._slack_channels
            if self._slack_owner_user_ids:
                slack = gateway.get("slack") if isinstance(gateway.get("slack"), dict) else {}
                slack["owner_user_ids"] = self._slack_owner_user_ids
                gateway["slack"] = slack
        else:
            gateway["slack_enabled"] = False

        # Discord (nested gateway.discord.* — the ONLY form the daemon
        # reads; mirrors the fast path's _default_config nesting)
        discord = gateway.get("discord")
        if not isinstance(discord, dict):
            discord = {}
        if "discord" in self._gateways:
            discord["enabled"] = True
            discord["token"] = self._discord_token
            discord["guild_ids"] = self._discord_guild_ids
            discord.setdefault("channel_ids", [])
            if self._discord_owner_user_ids:
                discord["owner_user_ids"] = self._discord_owner_user_ids
            gateway["discord"] = discord
        elif discord:
            discord["enabled"] = False
            gateway["discord"] = discord

    def _save_config(self, cfg: dict[str, Any]) -> None:
        """Write config dict to YAML file and update .gitignore."""
        self._config_path.parent.mkdir(parents=True, exist_ok=True)
        with self._config_path.open("w", encoding="utf-8") as fh:
            yaml.dump(cfg, fh, default_flow_style=False, sort_keys=False)

        # Print summary of what was written
        model = cfg.get("model", {})
        gw = cfg.get("gateway", {})
        provider = model.get("provider", "?")
        if ProviderRegistry.is_cloud(provider):
            env = model.get("api_key_env", "?")
            print(f"  + Model provider: {provider} (key: ${env})")
        else:
            print(f"  + Model provider: {provider} @ {model.get('base_url', '?')}")
        if model.get("model"):
            print(f"  + Model: {model['model']}")
        gateways_active: list[str] = []
        if gw.get("telegram_enabled"):
            token = gw.get("telegram_token", "")
            masked = f"...{token[-4:]}" if len(token) > 8 else "****"
            print(f"  + Gateway: Telegram (token: {masked})")
            gateways_active.append("telegram")
        if gw.get("slack_enabled"):
            token = gw.get("slack_bot_token", "")
            masked = f"...{token[-4:]}" if len(token) > 8 else "****"
            print(f"  + Gateway: Slack (bot token: {masked})")
            gateways_active.append("slack")
        discord_cfg = gw.get("discord") if isinstance(gw.get("discord"), dict) else {}
        if (discord_cfg or {}).get("enabled"):
            token = (discord_cfg or {}).get("token", "")
            masked = f"...{token[-4:]}" if len(token) > 8 else "****"
            print(f"  + Gateway: Discord (token: {masked})")
            gateways_active.append("discord")
        if not gateways_active:
            print("  + Gateway: CLI only")
        print("  + Config saved")

        # Ensure prometheus.yaml is in .gitignore (it may contain secrets)
        self._ensure_gitignore()

    def _ensure_gitignore(self) -> None:
        """Add config/prometheus.yaml to .gitignore if not already there."""
        if self._config_path != _REPO_CONFIG:
            return  # user-dir config isn't inside a repo
        gitignore = self._config_path.parents[1] / ".gitignore"
        entry = "config/prometheus.yaml"
        if gitignore.exists():
            content = gitignore.read_text(encoding="utf-8")
            if entry in content:
                return
            if not content.endswith("\n"):
                content += "\n"
            content += f"\n# Prometheus config (contains bot tokens)\n{entry}\n"
            gitignore.write_text(content, encoding="utf-8")
        else:
            gitignore.write_text(f"# Prometheus config (contains bot tokens)\n{entry}\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Step 5: Smoke test
    # ------------------------------------------------------------------

    def _run_smoke_test(self) -> bool:
        """Send a simple prompt to the model and verify a response."""
        import os
        import time

        print("\nRunning smoke test...")
        print("  Testing LLM connection...")

        try:
            t0 = time.monotonic()

            headers: dict[str, str] = {"Content-Type": "application/json"}
            payload: dict[str, Any] = {
                "model": self._model_name or "local",
                "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
                "max_tokens": 32,
                "stream": False,
            }

            if self._provider == "anthropic":
                # Anthropic uses a different API format
                api_key = os.environ.get(self._api_key_env, "")
                if not api_key:
                    print(f"  x ${self._api_key_env} not set — skipping smoke test.")
                    return True
                url = "https://api.anthropic.com/v1/messages"
                headers["x-api-key"] = api_key
                headers["anthropic-version"] = "2023-06-01"
                payload = {
                    # Smoke-test fallback only — the wizard always sets
                    # _model_name by this point. Kept in step with
                    # _CLOUD_FAST_PROVIDERS["anthropic"].
                    "model": self._model_name or CLAUDE_SETUP_DEFAULT,
                    "max_tokens": 32,
                    "messages": [{"role": "user", "content": "What is 2+2? Reply with just the number."}],
                }
                resp = httpx.post(url, json=payload, headers=headers, timeout=60.0)
                resp.raise_for_status()
                elapsed = time.monotonic() - t0
                data = resp.json()
                content = data.get("content", [])
                text = content[0].get("text", "") if content else ""
            elif ProviderRegistry.is_cloud(self._provider):
                # OpenAI-compatible cloud provider
                api_key = os.environ.get(self._api_key_env, "")
                if not api_key:
                    print(f"  x ${self._api_key_env} not set — skipping smoke test.")
                    return True
                defaults = CLOUD_DEFAULTS.get(self._provider, {})
                base = self._base_url or defaults.get("base_url", "")
                base = base.rstrip("/")
                if base.endswith("/v1"):
                    url = f"{base}/chat/completions"
                else:
                    url = f"{base}/v1/chat/completions"
                headers["Authorization"] = f"Bearer {api_key}"
                resp = httpx.post(url, json=payload, headers=headers, timeout=60.0)
                resp.raise_for_status()
                elapsed = time.monotonic() - t0
                data = resp.json()
                choices = data.get("choices", [])
                text = (choices[0].get("message", {}).get("content", "") or "").strip() if choices else ""
            else:
                # Local provider
                url = f"{self._base_url.rstrip('/')}/v1/chat/completions"
                resp = httpx.post(url, json=payload, headers=headers, timeout=60.0)
                resp.raise_for_status()
                elapsed = time.monotonic() - t0
                data = resp.json()
                choices = data.get("choices", [])
                text = (choices[0].get("message", {}).get("content", "") or "").strip() if choices else ""

            print('  Sending test prompt: "What is 2+2?"')
            print(f"  Response: {text!r}")

            if "4" in text:
                print(f"  + Smoke test passed ({elapsed:.1f}s)")
                return True
            else:
                print(f"  ~ Smoke test got a response but '4' not found ({elapsed:.1f}s)")
                print("    The model is reachable — response quality may vary.")
                return True

        except Exception as exc:
            print(f"  x Smoke test failed: {exc}")
            print()
            print("  Config was saved. Fix the issue and test manually:")
            print('    oara --once "What is 2+2?"')
            return False

    # ------------------------------------------------------------------
    # Identity generation (CLEAN-SLATE)
    # ------------------------------------------------------------------

    def _setup_identity(self) -> None:
        """Generate identity files if they don't exist yet."""
        from prometheus.cli.generate_identity import detect_hardware, generate_identity_files

        soul_path = get_config_dir() / "SOUL.md"
        if soul_path.exists():
            print(f"\n  Identity files already exist at {get_config_dir()}/")
            response = _input("  Regenerate identity? [y/N]", "n")
            if response.lower() != "y":
                return

        print("\n  Let's set up your Prometheus identity.\n")

        owner_name = _input("  Your name", "User")
        owner_desc = _input("  Brief description (e.g., 'engineer, builds robots') [optional]", "")

        print("\n  Detecting hardware...")
        hardware = detect_hardware()
        print(f"    Hostname: {hardware['hostname']}")
        print(f"    OS:       {hardware['os']} {hardware['arch']}")
        if hardware.get("gpu"):
            print(f"    GPU:      {hardware['gpu']}")
        else:
            print("    GPU:      not detected")

        print("\n  Hardware layout:")
        layout = _ask_choice("  How is your hardware set up?", [
            "Single machine (everything runs here)",
            "Split setup (brain + GPU on separate machines)",
        ], default=1)

        brain_name = None
        gpu_name = None
        hardware_layout = "single"
        if layout == 2:
            brain_name = _input("  Name for brain/storage machine", "Brain")
            gpu_name = _input("  Name for GPU/inference machine", "GPU")
            hardware_layout = "split"

        print("\n  Generating identity files...")
        results = generate_identity_files(
            owner_name=owner_name,
            hardware=hardware,
            hardware_layout=hardware_layout,
            gpu_machine_name=gpu_name,
            brain_machine_name=brain_name,
            owner_description=owner_desc,
            overwrite=True,
        )

        for filename, status in results.items():
            print(f"    {filename}: {status}")
        print()

    # ------------------------------------------------------------------
    # Vision hint (VISION-DETECT)
    # ------------------------------------------------------------------

    def _check_vision_hint(self) -> None:
        """After smoke test, check if the provider supports vision."""
        if self._provider != "llama_cpp":
            return
        try:
            from prometheus.providers.llama_cpp import LlamaCppProvider
            provider = LlamaCppProvider(base_url=self._base_url)
            has_vision = asyncio.run(provider.detect_vision())
            if has_vision:
                print("  Vision: enabled (multimodal)")
            else:
                print("  Vision: not available")
                model = (self._model_name or "").lower()
                vision_capable = ("gemma", "llava", "qwen-vl", "pixtral", "minicpm-v")
                if any(v in model for v in vision_capable):
                    print(
                        f"  Hint: {self._model_name} supports vision. "
                        "Restart llama.cpp with --mmproj to enable."
                    )
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Step 6: Summary
    # ------------------------------------------------------------------

    def _print_summary(self, passed: bool) -> None:
        model_display = self._model_name or "(auto-detect)"
        provider_display = self._provider

        print()
        print("=" * 55)
        if passed:
            print("   + Prometheus is ready!")
        else:
            print("   ~ Prometheus config saved (smoke test failed)")
        print("=" * 55)
        print()
        print(f"  Model:    {model_display} via {provider_display}")

        # Gateway summary
        gw_parts: list[str] = []
        if "telegram" in self._gateways:
            if self._telegram_bot_name:
                gw_parts.append(f"Telegram (@{self._telegram_bot_name})")
            else:
                gw_parts.append("Telegram")
        if "slack" in self._gateways:
            if self._slack_workspace:
                gw_parts.append(f"Slack ({self._slack_workspace})")
            else:
                gw_parts.append("Slack")
        if "discord" in self._gateways:
            if self._discord_bot_name:
                gw_parts.append(f"Discord ({self._discord_bot_name})")
            else:
                gw_parts.append("Discord")
        if not gw_parts:
            gw_parts.append("CLI only")
        print(f"  Gateway:  {' + '.join(gw_parts)}")

        print(f"  Config:   {self._config_path}")
        print(f"  Data:     {get_config_dir()}")
        print()
        print("Start Prometheus:")
        print()
        print("  Interactive:  prometheus")
        print('  One-shot:     oara --once "your question"')
        print("  Daemon:       oara daemon   (Beacon dashboard on http://localhost:8005)")
        print("                first start mints a web API token — printed once;")
        print("                `oara token show` re-prints it")
        print("  Health check: oara doctor")
        from prometheus.providers.loaded_window import setup_note
        if note := setup_note({"model": {"provider": self._provider, "base_url": self._base_url,
                                         "model": self._model_name}}):
            print(f"\n  ! {note}")
        if "telegram" in self._gateways and self._telegram_bot_name:
            print()
            print(f"Send /start to @{self._telegram_bot_name} to begin.")
        if "slack" in self._gateways:
            print()
            print("Mention @prometheus in a Slack channel to chat.")
        if "discord" in self._gateways:
            print()
            print("DM your Discord bot (or type /prometheus in a whitelisted "
                  "server) to begin.")
        print()
        print("=" * 55)

        # Onboarding Phase 1, item 1: the "Connect a client (Beacon)"
        # block — address + token in one place, printed at the very end
        # of BOTH wizard paths (rich here; fast in cli/init.run_init).
        from prometheus.config.api_token import format_connect_client_block
        config: dict[str, Any] = {}
        try:
            with self._config_path.open(encoding="utf-8") as fh:
                config = yaml.safe_load(fh) or {}
        except (OSError, yaml.YAMLError) as exc:
            # An empty config prints a connect block with no token and no
            # host — indistinguishable from a fresh install, and the operator
            # would copy it.
            log.error(
                "setup wizard: UNREADABLE — cannot read %s (%s: %s); the "
                "connect block below is built from an EMPTY config and will "
                "be missing your token and host",
                self._config_path, type(exc).__name__, exc,
            )
        print(format_connect_client_block(config), end="")

    # ------------------------------------------------------------------
    # Re-run handling
    # ------------------------------------------------------------------

    def _offer_migration(self) -> None:
        """Detect Hermes/OpenClaw and offer migration before setup."""
        from prometheus.cli.migrate import detect_sources, run_migration

        sources = detect_sources()
        if not sources:
            return

        print("\n  Existing agent installations detected:\n")
        for name, path in sources.items():
            label = "Hermes Agent" if name == "hermes" else "OpenClaw"
            print(f"    {label}: {path}")
        print()

        for name, path in sources.items():
            label = "Hermes Agent" if name == "hermes" else "OpenClaw"
            resp = _input(
                f"  Import your {label} data (memories, skills, config)? [Y/n]", "Y"
            )
            if resp.lower() in ("y", ""):
                import argparse
                args = argparse.Namespace(
                    source_type=name,
                    source_path=str(path),
                    dry_run=False,
                    overwrite=False,
                    preset="user-data",
                    skill_conflict="skip",
                    yes=True,
                )
                run_migration(args)
                print()

    def _backup_path(self) -> Path:
        """``<config>.bak``, or ``.bak.1``, ``.bak.2``… if that exists.

        A backup that silently replaces an older backup is the same class of
        bug this whole change is about.
        """
        base = self._config_path.with_suffix(self._config_path.suffix + ".bak")
        if not base.exists():
            return base
        for n in range(1, 1000):
            candidate = Path(f"{base}.{n}")
            if not candidate.exists():
                return candidate
        raise OSError(f"could not find a free backup name beside {base}")

    def _handle_unreadable_config(self) -> bool:
        """Refuse to overwrite an unparseable config. True = safe to continue.

        Non-interactive runs NEVER continue: there is nobody to consent, and
        the caller (cli/setup.py) turns False into exit status 1. Interactive
        runs are offered a backup, defaulting to cancel.
        """
        path, exc = self._unreadable_config  # type: ignore[misc]
        print(
            f"\nERROR: {path} exists but could not be parsed.\n"
            f"  {type(exc).__name__}: {exc}\n",
            file=sys.stderr,
        )

        if not sys.stdin.isatty():
            print(
                "Refusing to overwrite it. Setup would replace this file with "
                "a fresh config,\nand a YAML typo is not a reason to lose a "
                "working configuration.\n\n"
                "Fix the file, or move it aside, then run setup again:\n"
                f"  mv {path} {path}.bak\n",
                file=sys.stderr,
            )
            return False

        choice = _ask_choice(
            "Setup would REPLACE this file. What would you like to do?",
            [
                f"Back it up to {self._backup_path().name} and start fresh",
                "Cancel — I will fix or move the file myself",
            ],
            default=2,
        )
        if choice != 1:
            print(f"\nCancelled. {path} is unchanged.", file=sys.stderr)
            return False

        backup = self._backup_path()
        try:
            backup.write_bytes(path.read_bytes())
        except OSError as backup_exc:
            # Could not back up => must not overwrite. Failing to protect the
            # file is not a licence to destroy it.
            print(
                f"\nCould not write the backup ({type(backup_exc).__name__}: "
                f"{backup_exc}).\nRefusing to continue — {path} is unchanged.",
                file=sys.stderr,
            )
            log.error("setup wizard: backup to %s failed: %s", backup, backup_exc)
            return False

        print(f"\nBacked up to {backup}\nContinuing with a fresh setup.\n")
        log.warning(
            "setup wizard: unparseable config %s backed up to %s before "
            "overwrite (operator confirmed)", path, backup,
        )
        self._unreadable_acknowledged = True
        self._unreadable_config = None
        return True

    def _ask_rerun(self) -> int:
        """Ask what to do when config already exists. Returns 1-4."""
        return _ask_choice(
            f"Existing configuration found at {self._config_path}",
            [
                "Start fresh (overwrite everything)",
                "Update model provider only",
                "Update gateway only",
                "Cancel",
            ],
            default=4,
        )

    # ------------------------------------------------------------------
    # Config helpers
    # ------------------------------------------------------------------

    def _load_existing_config(self) -> dict[str, Any] | None:
        """Load existing config if it exists.

        Returns None both when the file is absent and when it is unparseable —
        but in the second case it also sets ``_unreadable_config``, which
        ``run()`` checks before anything can write. Callers other than run()
        get the historical None and stay simple.
        """
        if self._unreadable_acknowledged:
            # The operator saw the error, took a backup, and chose to proceed.
            # Re-reading would re-raise and re-refuse mid-write.
            return None
        if self._config_path.exists():
            try:
                with self._config_path.open(encoding="utf-8") as fh:
                    return yaml.safe_load(fh) or {}
            except (OSError, yaml.YAMLError) as exc:
                # RECORDED, not merely logged. Returning None means "no
                # existing config", and `run()` then skips the overwrite
                # prompt entirely (`if existing and ...` is False) and writes
                # a fresh file over the one it could not parse. A log line
                # does not stop that: a non-interactive run has nobody to read
                # it, and an interactive operator sees it scroll past above a
                # successful-looking setup.
                #
                # So the state is carried to run(), which refuses. This is the
                # only site in the config-honesty sweep with real data loss,
                # and the only one that does not need DEFAULTS_PATH to be
                # wrong to cause it.
                log.error(
                    "setup wizard: UNREADABLE — %s exists but could not be "
                    "read (%s: %s); refusing to overwrite it.",
                    self._config_path, type(exc).__name__, exc,
                )
                self._unreadable_config = (self._config_path, exc)
                return None
        return None

    def _prefill_from(self, cfg: dict[str, Any]) -> None:
        """Pre-fill wizard state from existing config."""
        model = cfg.get("model", {})
        self._provider = model.get("provider", "llama_cpp")
        self._base_url = provider_base_url(self._provider, model.get("base_url", "http://localhost:8080"))
        self._model_name = model.get("model", "")
        self._api_key_env = model.get("api_key_env", "")

        gw = cfg.get("gateway", {})
        discord_cfg = gw.get("discord") if isinstance(gw.get("discord"), dict) else {}

        slack_nested = gw.get("slack") if isinstance(gw.get("slack"), dict) else {}

        self._gateways = set()
        if gw.get("telegram_enabled", False):
            self._gateways.add("telegram")
        if gw.get("slack_enabled", False) or (slack_nested or {}).get("enabled"):
            self._gateways.add("slack")
        if (discord_cfg or {}).get("enabled"):
            self._gateways.add("discord")

        self._telegram_token = gw.get("telegram_token", "")
        self._telegram_chat_ids = gw.get("allowed_chat_ids", [])
        self._slack_bot_token = gw.get("slack_bot_token", "") or (slack_nested or {}).get("bot_token", "")
        self._slack_app_token = gw.get("slack_app_token", "") or (slack_nested or {}).get("app_token", "")
        self._slack_channels = gw.get("slack_channels") or (slack_nested or {}).get("allowed_channels", []) or []
        self._discord_token = (discord_cfg or {}).get("token", "")
        self._discord_guild_ids = (discord_cfg or {}).get("guild_ids", []) or []
        self._telegram_owner_ids = gw.get("owner_user_ids", []) or []
        self._slack_owner_user_ids = (slack_nested or {}).get("owner_user_ids", []) or []
        self._discord_owner_user_ids = (discord_cfg or {}).get("owner_user_ids", []) or []
