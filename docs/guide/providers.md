# Models & providers

Prometheus is built for local inference first — llama.cpp or Ollama on your own GPU, with a Model Adapter Layer that makes open models reliable in a tool loop. But the same daemon speaks to ten-plus providers, cloud included, and you can switch any single chat to a cloud model with one slash command and come home with `/local`. This page covers the local backends, the cloud providers and their keys, per-chat overrides, the SuperGrok subscription sign-in, key management, the router, force-search, and image/video generation.

[← README](../../README.md)

## Local backends

Prometheus talks to any inference server over HTTP; localhost or remote, it doesn't care.

- **llama.cpp** (`provider: llama_cpp`, default port 8080) — the first-class backend. This is the only backend that gets **GBNF grammar enforcement**: when the server isn't parsing the model's tool calls natively (adapter tier `full`, or a round that forces a tool), Prometheus sends a grammar, so tool calls are constrained while the model is still generating. Models the server parses natively (tier `light`) send their tools in the request and get no Prometheus grammar. Controlled by `model.grammar_enforcement: true` (the default). The loaded model is auto-detected from the server at startup — swap the GGUF, restart, done. A llama-server started with `--api-key` works too: put the key in the env file and name its variable in `model.api_key_env` (or a backend's `api_key_env`); it is sent as a bearer token on every request, and never logged. Without one, no `Authorization` header is sent.
- **Ollama** (`provider: ollama`, default port 11434) — fully supported. A fallback model, Ollama or any other, is set under `model.fallback`.
- **TensorFold** (`provider: tensorfold`, default port 8080) — native Zig inference engine for Apple Silicon (Metal) and NVIDIA CUDA. Speaks the OpenAI-compatible API (`/v1/chat/completions`, `/v1/models`), reports `owned_by: "tensorfold"` plus its served `context_length` and `capabilities` so setup and `backends:` disambiguate it cleanly from `llama-server` on `:8080`. Supports optional `--api-key` / `TENSORFOLD_API_KEY` via `api_key_env` and `TENSORFOLD_BASE_URL` overrides.
- **LM Studio, vLLM, LiteLLM, Together, …** — anything that serves the OpenAI-compatible chat API works: use `provider: lm_studio`, `provider: vllm`, or `provider: openai_compatible` with a `base_url` pointing at it. For what Prometheus sends it, an `openai_compatible` server counts as local when that address is on this computer, your home network or your tailnet, and as a hosted provider anywhere else. The address is read as written, without looking it up: a home server under your own domain name counts as hosted. `oara setup` probes the standard ports for local servers (llama.cpp or TensorFold :8080, Ollama :11434, LM Studio :1234, vLLM :8000) and writes the config for whichever it finds.

### Tool calls on vLLM, LM Studio and other OpenAI-compatible servers

Every model family writes tool calls in its own style, and the server has to turn that style into a proper call. Ollama and llama.cpp read the style from the model itself. **vLLM has to be told**, when you start it:

```bash
vllm serve <model> --enable-auto-tool-choice --tool-call-parser <style>
```

The names after `--tool-call-parser` are styles, not models; vLLM's [tool calling page](https://docs.vllm.ai/en/stable/features/tool_calling/) lists which model family uses which. A fine-tune uses its parent's.

Prometheus checks this by trying it. In the background, it offers the main model's server one made-up tool with a fixed question, once plain and once streamed; the tool is never run, and nothing of yours is in the request. If the call comes back properly, a model that `config/model_registry.yaml` doesn't list gets adapter tier `light`: its tools go in the request and the system prompt is left alone. Neither the start nor a chat waits for the check, so the first turns after a start may still run on tier `full`. It is made again when the server comes up later than Prometheus, restarts, or serves another model (a restart that is over within a minute or two can go unnoticed). The server that a per-chat pick, a routing rule or a `router.fallback` entry leads to is asked the same way, once a turn goes there; if it answers one request at a time, the test takes its turn between that chat's own requests. `adapter.model_tiers` and the registry still decide first.

Who is asked: `vllm`, `lm_studio` and `tensorfold` servers wherever `base_url` points, so also a GPU box you rent; an `openai_compatible` server only at a home address; the cloud providers never.

A coding run and a worker (`--worker`) make the test before they start, unless `adapter.model_tiers` or the registry already decides. A `--once` run and a chat started with `--route` don't make it and stay on `full` for a model that isn't listed; name the model in `adapter.model_tiers` for those.

**"Tool calls don't work on this server"**, in the log or in `oara doctor`, means the server refused a request that offered a tool, or the model's call came back as plain text or with broken arguments. On vLLM, check that both settings above are there and that the style matches the model. Until then Prometheus describes the tools in the system prompt and reads the calls from the text, unless `adapter.model_tiers` or the registry says otherwise.

`oara doctor` makes the same test call each time you run it. LM Studio may load the model named in `model.model` for it, as it does for a chat.

### How long a reply can be

Each request says how many tokens the reply may use. On a vLLM, LM Studio or TensorFold server that reports its context window, that is up to 16,384 for a model Prometheus has no own figure for, but never more than a quarter of the window (8,192 on a 32k window), and less when a long conversation leaves less room. Without a reported window, or when you set the model's `effective_limit` in `context.model_overrides`, it is 4,096, as it is on llama.cpp and Ollama. Coding runs, and the terminal chat and workers on vLLM or LM Studio, don't read the window, so they stay at 4,096.

To set it yourself, for any model:

```yaml
context:
  model_overrides:
    "my-model":
      max_output_tokens: 16384
```

When a reply reaches the limit in the middle of a tool call, the call is not run and the model is asked to send it in smaller pieces. If nothing makes up for it, the turn's last message says what was cut off.

### Multi-machine setups

The daemon and the GPU don't have to share a box. Point `base_url` at the inference machine — over your LAN, Tailscale, WireGuard, whatever:

```yaml
model:
  provider: "llama_cpp"
  base_url: "http://gpu-machine:8080"    # or a Tailscale IP / MagicDNS name
  fallback:
    - provider: "ollama"
      base_url: "http://gpu-machine:11434"
    - provider: "anthropic"
      api_key_env: "ANTHROPIC_API_KEY"
      model: "claude-haiku-4-5-20251001"
```

To move the main model without editing the file (a container, or one config shared by two boxes), set `PROMETHEUS_LLAMA_CPP_URL` or `PROMETHEUS_OLLAMA_URL`. Each replaces `model.base_url` while `model.provider` is its own provider (`llama_cpp` is the default when none is named), and the daemon logs a warning naming it when it is not. `fallback` entries and named backends keep their own URLs. Give the server's origin, `http://gpu-machine:8080`; the provider adds `/v1/chat/completions` itself. For `llama_cpp` and `ollama`, here, in `model:` and under `backends:`, an address that ends in `/v1` is the same server as one that doesn't.

### Named backends — the registry

Every local inference box the daemon can be pointed at lives in one table: the primary from `model:` (registered automatically as `local`) plus each entry under `backends:` in `prometheus.yaml`. The daemon probes them all at boot, in parallel, bounded by one timeout each, and again on demand — so "what is the 4090 serving right now" is a question the daemon answers, not one you curl by hand.

```yaml
backends:
  4090:
    provider: llama_cpp
    base_url: http://gpu-box:8080
    api_key_env: GPU_BOX_LLAMA_KEY                       # only if llama-server runs with --api-key
  mini:
    provider: ollama
    base_url: http://localhost:11434
    model: qwen2.5:14b-instruct                          # the model this backend serves for us
    models: [qwen2.5:14b-instruct, qwen2.5:7b-instruct]  # vetted choices (ollama swaps per request)
    context_limit: 32768                                 # a HINT, used only when the probe cannot size it

backend_probe:
  ttl_s: 60        # a read older than this re-probes
  timeout_s: 5.0   # per backend
```

What a probe records, per backend: the served model (llama.cpp `/props` + `/v1/models`; ollama `/api/tags`, `/api/ps`, `/api/show`; TensorFold `/v1/models`; vLLM, LM Studio, and OpenAI-compatible servers via `local_probe` across `/api/v0/models`, `/version`, and `/v1/models`), the **reported** context window, **detected** vision, latency, and `changed_at` — set when a box starts serving a different model than it did last time, so a llama-server restarted onto another GGUF is known at the next read rather than the next daemon restart. A failed probe keeps the last good facts visible and flips `ok` with the error; a backend nothing has asked yet says `probed: false`, which is different from down.

Where it shows: `/backends` on every chat surface and in Beacon (`refresh` forces a re-probe), `GET /api/backends` (`?refresh=1`), `POST /api/backends/{name}/probe`, and the `backends` block on `/api/status` — cache only there, so a status call never waits on a dead box.

Names become slash commands, so they follow Telegram's grammar (`[a-z0-9_]{1,32}`) and may not collide with a cloud preset or a built-in command. A bad entry is refused with its reason — logged at boot and listed by `/backends` — and the rest still load. Local providers (`llama_cpp`, `ollama`, `vllm`, `lm_studio`, `tensorfold`, and `openai_compatible`) are backends; cloud providers are slash-command presets.

One thing the registry deliberately does not do: it never changes what a box serves. llama-server is one model per process, and swapping it is a restart of that box's service, outside Prometheus. `/4090` points a chat at the box; what the box serves is the box's business, and the registry reports it.

### Switching a chat to a backend: `/4090`, `/mini`

Every configured backend is a slash command on every chat surface (`/4090` on Telegram, `/prometheus-4090` on Slack, `/prometheus provider 4090` on Discord) and a row in `GET /api/models` (Beacon's Models tab), through the **same per-session override path** the cloud commands use — `/claude` and `/4090` are one code path from the resolver down. Bare `/local` still means "back to the boot default".

What differs is the check that runs first. A cloud preset is checked for a credential; a backend is **probed, now**: the switch carries the box's served model (so the compactor budgets the window *that box reported for that model*), its detected vision, and the backend name — or it is refused with the probe's reason ("4090 is down — connect timeout"), so a dead box is a named refusal at the command rather than a failed turn later. Ollama backends take a model argument from their vetted list (`/mini qwen2.5:7b-instruct`, REST key `mini:qwen2.5:7b-instruct`); a llama.cpp backend serves one model and takes none.

The context window follows the box. `/api/status`, `/api/lcm`, and `/context` report the window in force for *that* session with a source that names the backend — `detected:4090`, or `backend_config:mini` when the operator's `context_limit` hint had to stand in — and a box that restarts onto a different model is re-sized on the next turn, not the next daemon restart. A local backend with nothing detected falls to the configured global, never to the cloud default.

Backend overrides **persist**: the binding is stored beside the session's workspace and re-applied at boot — onto a box the boot probe found up, and only those. A session whose box is down comes back on the primary, noted once in the boot log. Cloud overrides stay RAM-only, as they always were.

## Thinking on or off

Many models think before they answer. That can help with hard work, and it makes a chat slow. One setting decides it, for the main model (`model.thinking`) and for each saved machine (`backends.<name>.thinking`):

| | Chats, bots, routines | Coding runs | Titles, summaries, memory |
|---|---|---|---|
| `auto` | llama.cpp and Ollama: off. vLLM, LM Studio, TensorFold, plain servers: as the server does by itself | On where the model thinks by itself | Off |
| `on` | On | On | Off |
| `off` | Off | Off | Off |

Change it in the app, with `PUT /api/model/thinking` or `PUT /api/backends/{name}/thinking`, or in the file. Through the app or the API it counts from the next message, without a restart. Cloud models are not affected. An `openai_compatible` server at a public address counts as one: it is sent nothing about thinking, titles and memory included, until you choose `on` or `off` for it. The older `suppress_thinking` line does nothing there.

Not every model can be switched, and a server can ignore the request without saying so. So Prometheus asks each model three short questions (at most 64 tokens each) and looks at the answers: `works`, `always_on`, `always_off`, or `refused` when the server refuses the request. This never loads a model or wakes a machine: a main model on llama.cpp, vLLM or TensorFold is asked after the start, and any other model, or one on a saved machine, after its first real answer. Where thinking can't be turned off, titles and memory get more room, so they still get an answer.

The older `model.suppress_thinking` keeps working. `true` turns thinking off in chats and leaves coding runs alone, on every engine. `false` turns it on; on llama.cpp that includes titles and memory, as before. When both lines are there, `thinking` wins.

## Adapter strictness

The Model Adapter Layer validates every tool call before execution and repairs what it can (fuzzy tool-name matching, JSON extraction from markdown fences, type coercion). How aggressively it intervenes is the **strictness tier**:

| Tier | For | Behavior |
|------|-----|----------|
| `STRICT` | small local models (7–14B) | full validation, aggressive repair, more retries |
| `MEDIUM` | capable local models (Qwen, Gemma) | validation + repair, standard retries |
| `NONE` | cloud APIs | passthrough — these providers already handle tool calling well |

One repair runs at every strictness, though not for cloud providers, whose calls skip the adapter entirely: a `null` for an optional parameter is read as "not given", so it is dropped and the parameter's default applies (small local models write `"limit": null` for a parameter they mean to leave unset). It is recorded as a `null_drop` repair. A `null` for a required parameter is still refused.

You normally don't set this by hand: cloud providers get `NONE` automatically, local models get a sensible default. With `adapter.adaptive_strictness: true` (off by default), the adapter tunes per-tool strictness from its own telemetry — if a tool's success rate over the last `strictness_window` calls (default 100) drops below `strictness_threshold` (default 0.8), that tool gets stricter handling.

## Cloud providers

Every cloud provider except Anthropic rides the same OpenAI-compatible wire format; Anthropic has a native provider. Each service reads its key from one environment variable (in `~/.config/prometheus/env` — never in the yaml):

| Provider | Config name | Env var | Default model |
|----------|-------------|---------|---------------|
| OpenAI | `openai` | `OPENAI_API_KEY` | `gpt-5.6-luna` |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` | `claude-haiku-4-5-20251001` |
| Google Gemini | `gemini` | `GEMINI_API_KEY` | `gemini-3.5-flash-lite` |
| xAI (Grok) | `xai` | `XAI_API_KEY` *or* SuperGrok OAuth | `grok-4.7` |
| DeepSeek | `deepseek` | `DEEPSEEK_API_KEY` | `deepseek-flash` |
| Kimi (Moonshot) | `kimi` | `MOONSHOT_API_KEY` | `kimi-k2.6` |
| GLM (Z.ai / Zhipu) | `glm` | `ZAI_API_KEY` | `glm-5.3` |
| MiMo (Xiaomi) | `mimo` | `MIMO_API_KEY` | `mimo-v2.6-pro` |
| Qwen (Alibaba Model Studio) | `qwen` | `QWEN_API_KEY` | `qwen3.8-max` |
| OpenRouter | `openrouter` | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-5` |

**Every provider in this table can be chosen in setup:** `POST /api/setup/configure` with `{"provider": "gemini", "api_key": "..."}` (and optionally `model`), `oara setup --provider gemini` with the key already in the environment or the env file, or the interactive menu. `GET /api/setup/detect` lists them all with whether the daemon already holds each key (never the value). Setup writes the key under the variable in the table, and only that one: `GEMINI_API_KEY`, not `GOOGLE_API_KEY`, which the daemon does not read. xAI's SuperGrok sign-in is a route of the running daemon, so setup itself takes an `XAI_API_KEY`.

**OpenRouter** is one account in front of many vendors' models, OpenAI-compatible, so it goes through the same provider class as the others and runs under tier `off` (the API enforces tool-call structure). Its model ids are OpenRouter's own, `vendor/model`. The setup default is a mid-tier **paid** model, never a free one: free models are capped at 50 requests a day and their hosts often train on what they are sent. It needs credit on the OpenRouter account; with none, requests are refused with HTTP 402 and `POST /api/setup/check-key` says `no_credit`. Spend on a priced OpenRouter model is metered like any cloud model; a model OpenRouter lists that Prometheus has no price row for is reported as unpriced (`unknown`), never as free. Setup is `POST /api/setup/configure` with `{"provider": "openrouter", "api_key": "..."}`, or `oara setup --fast --provider openrouter` with the key in the env file; `POST /api/setup/check-key` tells you first whether a key works. That check knows OpenRouter, Anthropic, OpenAI, Gemini and xAI; for every other provider a key is saved unconfirmed and the answer says so (`key_unchecked`).

**Changing your mind after setup** needs no reinstall. `PUT /api/model` with `{"provider": "anthropic", "api_key": "..."}` (and optionally `"model"`) switches the provider, model or key of a configured daemon; `GET /api/model` says what is running, what is saved and whether a restart is waiting, and `POST /api/model/check-key` asks whether a key works first. The key is checked before anything is saved, a refused key saves nothing, and the change takes effect when the daemon restarts (`POST /api/restart`). It switches between the cloud providers setup offers; moving to a local server is `oara setup`. A provider fixed by `PROMETHEUS_PROVIDER` or `PROMETHEUS_MODEL` in the daemon's environment cannot be changed here, and the route says so (`model_overridden`).

The defaults live in `src/prometheus/providers/registry.py` (`CLOUD_DEFAULTS`) and carry some hard-won footnotes:

- **xAI** — `grok-4.7` is requested *explicitly* because the `grok-3` / `grok-4` / `grok-latest` aliases currently serve grok-4.3.
- **DeepSeek** — the legacy `deepseek-chat` / `deepseek-reasoner` aliases are deprecated as of 2026-07-24; the defaults use V4 names. The reasoning flagship is `deepseek-v4-pro` if you want to pin it.
- **Kimi** — the default base URL is the international endpoint (`api.moonshot.ai`). A separate CN endpoint (`api.moonshot.cn`) exists with *separate keys*; set `base_url` in config if your key is CN-issued.
- **Qwen** — the default is Alibaba's international **pay-as-you-go** endpoint (`dashscope-intl.aliyuncs.com/compatible-mode/v1`), which takes an ordinary `sk-` Model Studio key. Alibaba also sells subscription plans (Token Plan, Coding Plan) on *different hosts with different keys* — per their docs the key/base-URL pairs "are completely isolated and must be used in matching pairs", and plan keys are limited to **interactive use in programming tools and agents**, explicitly not automated scripts, application backends, or other non-interactive callers. Point `slash_commands.qwen.base_url` at a plan endpoint only if your usage fits that scope; unattended paths (cron, briefings, evals, autonomous loops) do not. `QWEN_API_KEY` is deliberately separate from `DASHSCOPE_API_KEY`, which is the WAN image backend on another host.

Any of these can also be your **primary** model — set `model.provider` to the config name and you get the whole daemon (memory, wiki, security, profiles) on a cloud backend, no GPU required.

## Per-chat overrides: the slash commands

You don't have to change your primary model to borrow a cloud one. In any chat (Telegram, Slack, Discord, Beacon, CLI):

| Command | Routes to |
|---------|-----------|
| `/claude` | Anthropic |
| `/gpt` | OpenAI |
| `/gemini` | Google Gemini |
| `/xai` (alias `/grok`) | xAI |
| `/deepseek` `/kimi` `/glm` `/mimo` `/qwen` | DeepSeek / Moonshot / Z.ai / Xiaomi / Alibaba |
| `/local` | clears the override — back to your primary model |
| `/route` | shows which provider + model this chat is currently using |

Overrides are **session-scoped** (one Telegram chat, one Slack channel, one Beacon session) and **sticky** — they persist until you `/local`. Other chats, system paths (evals, benchmarks, smoke tests), and SENTINEL are unaffected. Set `router.overrides.sticky: false` if you'd rather each override apply to a single turn:

```yaml
router:
  overrides:
    enabled: true          # per-chat commands are active (this is the default)
    sticky: true           # persist until /local (false = one-shot)
```

A command only works once its provider's key is in `~/.config/prometheus/env` (or pasted into Beacon's Models tab) — otherwise it tells you which variable is missing.

### Configuring which model each command uses

Each slash command maps to a configurable provider + key env + model in `prometheus.yaml`:

```yaml
slash_commands:
  claude:
    provider: anthropic
    api_key_env: ANTHROPIC_API_KEY
    model: claude-sonnet-5-5    # alias OR pinned id — Anthropic resolves either
  gpt:
    provider: openai
    api_key_env: OPENAI_API_KEY
    model: gpt-5.6-luna
  gemini:
    provider: gemini
    api_key_env: GEMINI_API_KEY
    model: gemini-3.8-flash
  xai:
    provider: xai
    api_key_env: XAI_API_KEY
    model: grok-4.7             # request explicitly — grok-3/grok-4 aliases serve grok-4.3
  deepseek:
    provider: deepseek
    api_key_env: DEEPSEEK_API_KEY
    model: deepseek-flash       # reasoning flagship: deepseek-v4-pro
  kimi:
    provider: kimi
    api_key_env: MOONSHOT_API_KEY
    model: kimi-k2.6
  glm:
    provider: glm
    api_key_env: ZAI_API_KEY
    model: glm-5.3
  mimo:
    provider: mimo
    api_key_env: MIMO_API_KEY
    model: mimo-v2.6-pro
  qwen:
    provider: qwen
    api_key_env: QWEN_API_KEY
    model: qwen3.8-max
    # base_url is optional — omit it for Alibaba's international
    # pay-as-you-go endpoint. Set it to reach a different host, e.g. a
    # subscription plan (read the scope note above first) or a region:
    #   base_url: https://token-plan.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1
    #   base_url: https://coding-intl.dashscope.aliyuncs.com/v1
    #   base_url: https://dashscope-us.aliyuncs.com/compatible-mode/v1
```

`base_url` is honored on any of these blocks, not just Qwen — useful for the CN-vs-international endpoint splits noted above.

### Endpoint overrides: `<PROVIDER>_BASE_URL`

Every cloud provider also reads an endpoint variable from the env file: `OPENAI_BASE_URL`, `GEMINI_BASE_URL`, `XAI_BASE_URL`, `ANTHROPIC_BASE_URL`, `DEEPSEEK_BASE_URL`, `MOONSHOT_BASE_URL`, `ZAI_BASE_URL`, `MIMO_BASE_URL`, `QWEN_BASE_URL`, `OPENROUTER_BASE_URL`.

Resolution order is `base_url` in config → `<PROVIDER>_BASE_URL` → the built-in default. Unset simply falls through, so these cost nothing until you use one.

Prefer the env var over yaml when **the hostname identifies your account**. The motivating case: an Alibaba key issued against a workspace **403s on the shared regional host** and must use that workspace's own endpoint, which embeds the workspace id:

```bash
# ~/.config/prometheus/env  (0600)
QWEN_API_KEY=sk-...
QWEN_BASE_URL=https://ws-<workspace-id>.<region>.maas.aliyuncs.com/compatible-mode/v1
```

A 403 on a key you know is valid almost always means this. `oara doctor` reports whether `QWEN_BASE_URL` is set, so the endpoint override is visible when you are diagnosing one.

⚠ The repo's pre-commit hook does **not** recognise these hostnames — its host check matches `OAra-*` only. Keeping a workspace endpoint in the env file (gitignored, 0600) rather than yaml is what keeps it out of a commit; nothing will stop you if you paste it into tracked code.

**Anthropic-compatible third-party endpoints**: `ANTHROPIC_BASE_URL` now reaches the provider (the factory previously dropped it). Two caveats — the provider appends `/messages` unless the value already ends in it, so pass `.../apps/anthropic/v1` if the shim expects `/v1/messages`; and headers stay Anthropic's (`x-api-key`, `anthropic-version`, plus the prompt-caching beta when enabled). A shim that rejects those needs provider-side work, not just this passthrough.

### Switching models within a provider

`model:` sets the default a bare `/qwen` gives you. `models:` lists what else you can switch to:

```yaml
slash_commands:
  qwen:
    model: qwen3.8-max                  # the default — bare /qwen
    models:                             # everything selectable
      - qwen3.7-max
      - qwen3.8-flash
      - qwen3.7-max
```

Then, in any chat:

```
/qwen                  → the default (qwen3.8-max)
/qwen qwen3.8-flash    → switch to that model
/qwen qwen3.7-max summarize this  → switch, then ask, in one message
```

A leading token is read as a model **only** when it exactly matches one of the listed models, so `/qwen explain this` still just asks a question on the default. An unlisted model is rejected with the list rather than passed to the provider as a 404.

### These are defaults, not limits

**The model string is free-form.** Prometheus validates the *provider* name against a fixed list; it does not validate the *model*. Whatever you write in `model:` is sent to the provider as-is, so anything your provider ships is reachable today — name it, restart, done. A wrong name comes back as the provider's own 404; it is not something Prometheus refuses.

`model:` runs a model. `models:` additionally makes it **selectable in the UI**. You only need the second when you want the Models tab to offer it.

`GET /api/models` carries this as a `catalog_note` object, so a client can say so in the picker instead of implying a closed menu.

The same list flattens into `GET /api/models`, so Beacon's model picker shows one entry per model with no Beacon change. The default keeps the bare preset key (`qwen`); alternates get `qwen:<model>`.

Built-in lists ship for every preset, and are deliberately short — only names verified against provider docs, because a wrong name is a runtime 404 that looks like a Prometheus bug. **Your `models:` list replaces the built-in one entirely**, so a provider shipping something new is a config edit and a restart, never a release. Each list holds what the provider's own model-list page carried when it was last refreshed (2026-09-21). A model in the list without a price row still runs — `/status` reports its tokens as unpriced rather than as $0.00.

xAI lists only exact names a probe saw served as themselves: `grok-4.7` (the default) and `grok-4.5` (both checked 2026-12-02 on the SuperGrok OAuth surface). `grok-3` / `grok-4` / `grok-4-latest` are all silently served as grok-4.3, so offering them would be offering models you do not actually get.

Discovery-by-API was considered and rejected: xAI returns 403 on `GET /v1/models` for standard SuperGrok subscribers even though chat completions work, so enumeration cannot be relied on across providers. The list is configured, not enumerated.

Restart the daemon and grep the journal to verify the wiring:

```bash
systemctl --user restart prometheus.service
journalctl --user -u prometheus.service | grep slash_commands
# INFO  slash_commands.claude  → anthropic / claude-sonnet-5-5
# INFO  slash_commands.gpt     → openai / gpt-5.6-luna
# ...
```

Omit a command (or the whole section) and it falls back to conservative built-in defaults (cheap/fast, listed in `src/prometheus/router/model_router.py` under `OVERRIDE_PRESETS`) — the daemon logs a one-time WARN noting the fallback, so you're never guessing which model answered.

## xAI SuperGrok OAuth — sign in with a subscription

If you have a SuperGrok subscription, you don't need an xAI API key at all. Prometheus supports xAI's OAuth device-code flow:

**From Beacon** — open the **Models** tab and click **Sign in with SuperGrok**. Beacon shows a user code and the approval URL; open [accounts.x.ai](https://accounts.x.ai) (Beacon links you straight there), enter the code, approve, and Beacon's poll flips to signed-in. The tab shows the token's expiry and offers **Sign out**.

**From the CLI** — same flow, no Beacon needed:

```bash
python scripts/xai_oauth_login.py
```

Tokens land in `~/.prometheus/xai_oauth.json` and auto-refresh before expiry — sign in once and forget it.

When both a subscription and an `XAI_API_KEY` exist, the provider **prefers the subscription** and falls back to the key if the OAuth token is missing or unrefreshable. It also reports which auth mode it's actually using, so `/route` and the Models tab never leave you guessing whether a request billed your key or rode the subscription.

For scripting, the daemon exposes the same flow over REST:

- `GET /api/providers/xai/oauth` — status: `logged_in`, `expires_at`, plus `pending` / `user_code` while a login is in flight
- `POST /api/providers/xai/oauth/login` — starts a device login; returns the `verification_uri` + `user_code` immediately and polls to completion in the background
- `DELETE /api/providers/xai/oauth` — sign out

## Sign in with ChatGPT — use your ChatGPT Plus/Pro plan

If you have an eligible ChatGPT Plus or Pro plan, OAra Prometheus supports OpenAI's open-source [Sign in with ChatGPT](https://developers.openai.com/siwc/token-sharing-open-source) flow — no OpenAI API key, client secret, or partner key needed.

**From the CLI:**

```bash
oara chatgpt-login
# or:
uv run python scripts/chatgpt_oauth_login.py
```

This starts a local loopback callback on `http://127.0.0.1:1455/auth/callback`, opens your browser to OpenAI's authorization page with PKCE + dynamic client registration (`agent_name_hint=OAra Prometheus`), verifies the returned ID token against OpenAI's JWKS, and stores credentials in `~/.prometheus/chatgpt_oauth.json` (mode `0600`) with a persistent per-host `ext_agent_host_id`.

Useful flags:

- `oara chatgpt-login --status` — show the active ChatGPT account, host ID, granted scopes, and saved registrations
- `oara chatgpt-login --models` — list models available to your signed-in ChatGPT account (`GET /v1/models`)
- `oara chatgpt-login --new-account` / `--switch <client_id>` — manage multiple ChatGPT accounts or workspaces
- `oara chatgpt-login --reconsent` — re-request consent if ChatGPT plan usage (`chatgpt.tokens.use.direct`) was previously declined
- `oara chatgpt-login --logout` — revoke the renewable session remotely and clear local tokens (while retaining the client registration and host ID)
- `oara chatgpt-login --import-credentials <path>` — import credentials on a self-hosted VM while preserving the VM's own `ext_agent_host_id`

When signed in with ChatGPT plan usage enabled, the `openai` provider (`/gpt`, `model.provider: openai`) prefers the ChatGPT subscription and routes requests through OpenAI's **Responses API** (`POST https://api.openai.com/v1/responses`) with `store: false` and `stream: true`, enforcing OpenAI's SIWC preview constraints (no `role: "system"` message items, disallowed parameters omitted, unsupported hosted tools rejected). ChatGPT plan errors never silently fall back to another billing path. You can review and manage app usage limits in [ChatGPT Settings → Usage](https://chatgpt.com/#settings/Usage).

## Key management

![Beacon's Models tab — per-provider keys, auth-mode badges, and SuperGrok subscription sign-in](../assets/shots/extra-models-tab.png)

Three ways to manage provider keys, pick whichever fits:

- **Beacon's Models tab** — one row per service, paste a key, save. Saved keys are **never displayed again** (only a set/not-set state), take effect **immediately with no daemon restart**, and can be removed from the same row. Each service has a **"Get a key ↗"** link straight to the right console page (console.anthropic.com, console.x.ai, DashScope, the Kling dev console, …), so you're never hunting for where a key comes from.
- **Hand-edit the env file** — all keys live in `~/.config/prometheus/env` as plain `NAME=value` lines; both `oara daemon` and the systemd unit load it. Editing by hand requires a daemon restart.
- **Check without exposing** — `oara doctor` prints a set/not-set line for every known key variable without ever echoing values.

Secrets never go in the yaml, and a pre-commit hook blocks them from ever landing in the repo.

## Model Router

The router (`router:`) is the bigger, autonomous sibling of the slash commands: task-type classification (route coding tasks one way, chat another), fallback chains when a provider is down, and opt-in **cloud escalation** — when a tool call keeps failing validation past the adapter's retry budget, a subagent on a stronger provider attempts that one call and feeds the result back, while the main agent keeps running locally:

```yaml
router:
  smart_routing:
    enabled: false         # the default — task-type classification is opt-in
  rules: []                # the default — no routing rules
  fallback: []             # the default — no provider fallback chain
  escalation:
    enabled: false         # the default
    provider:
      provider: anthropic
      api_key_env: ANTHROPIC_API_KEY
      model: claude-sonnet-5
    as_subagent: true
    budget_usd: 1.00       # soft cost cap per escalation (future enforcement)
```

**Defaults, honestly:** the router object is built on every boot — that is what makes the override commands above work out of the box — but its autonomous halves ship **inert**: `rules` and `fallback` are empty, `smart_routing` and `escalation` are off. The per-chat overrides (`router.overrides`) are a separate, lightweight mechanism and ship **on**.

**Rules and fallback entries take a provider config** — `provider`, `model`, plus whatever that provider reads (`api_key_env`, `base_url`, `timeout`, …), and a rule adds `task_type` and `min_confidence`. An entry with no `provider`, an unknown one, or a key its provider never reads is skipped at boot. It gets one WARNING naming the entry and the key, and the same line appears under **Router** in `/doctor` and `oara doctor`. The daemon still starts with everything else. This catches a misspelt `api_key_env`, or one on an `ollama` entry, which sends no key.

**How the fallback chain is walked:** when the circuit breaker trips on tool-call formatting errors, the turn moves to the first `fallback` entry that is not the provider that just failed, and each later trip moves on again. The failed provider is known only by its provider name, so a failed `ollama` skips *every* `ollama` entry, including one on another box. List a chain whose neighbours are different providers. When no entry is left, a WARNING names the provider that failed and why each entry was skipped.

> **Renamed key.** This section was `model_router:` before GRAFT-ROUTER-WIRE v3. Nothing reads the old name: a config that still carries it gets a boot warning saying its rules are not being applied, and runs primary-only routing. Rename the block to `router:`.

## Force-search / `tool_choice`

Sometimes you don't want the model to *decide* whether to search — you want it to search. Two surfaces for the same mechanism:

- **Beacon** — the 🔍 toggle next to the composer forces the next turn to start with a web search.
- **API** — `POST /api/chat/send` accepts a `tool_choice` field: `auto` (default), `none`, `required` (must start with *some* tool call), or `{"tool": "web_search"}` (must start with *that* tool).

The directive is threaded all the way down the stack — API → agent loop → adapter → provider — and on llama.cpp it lands as **GBNF grammar selection**, so the forced tool call isn't a suggestion in the prompt, it's the only thing the model can emit. One caveat from the trenches: this is a per-turn directive, and it works because it's enforced at decode time, not because the model was asked nicely.

## Image generation

The `image_generate` tool has three backends:

| Backend | Cost | Needs |
|---------|------|-------|
| `pollinations` | free | nothing — hosted endpoint |
| `comfyui` | free (local GPU) | a local ComfyUI server with a FLUX checkpoint |
| `dashscope` | **paid** | `DASHSCOPE_API_KEY` (Alibaba WAN 2.5, async task API) |

The default `auto` probes local ComfyUI and falls back to Pollinations. **`auto` never selects the paid backend** — DashScope runs only on an explicit `backend=dashscope` argument or a deliberate `image_generation.default_backend: dashscope` in `prometheus.yaml`:

```yaml
image_generation:
  default_backend: auto              # auto | pollinations | comfyui | dashscope
  comfyui:
    base_url: "http://127.0.0.1:8188"
    default_model: "flux1-schnell-fp8.safetensors"
  dashscope:
    api_key_env: DASHSCOPE_API_KEY
    model: "wan2.7-image"
```

## Video generation

The `video_generate` tool drives the Kling 3.0 API (text-to-video, or image-to-video via `image_path`; 5s/10s durations). Paid and **dormant until keyed**: it needs `KLING_ACCESS_KEY` + `KLING_SECRET_KEY` from the [Kling console](https://app.klingai.com), and self-signs a short-lived HS256 JWT per request (stdlib only — no extra dependencies, and the keys never leave your machine). Renders take minutes; the tool polls (budget: `video_generation.kling.poll_budget_seconds`, default 600) and saves the finished `.mp4` to `~/.prometheus/cache/videos/`.

```yaml
video_generation:
  kling:
    access_key_env: KLING_ACCESS_KEY
    secret_key_env: KLING_SECRET_KEY
    base_url: "https://api-singapore.klingai.com"
    model_name: "kling-v3"
    poll_budget_seconds: 600
```

## Credential pools

For providers where you hold multiple keys, Prometheus can rotate them: a `CredentialPool` round-robins across the keys, marks a key dead on auth/rate-limit errors (a 429 rotates immediately), and revives dead keys after a cooldown (default 300 seconds). Key health is tracked per key; log lines show only the first/last few characters, never the full key.

## Honesty notes

- **Model IDs are configurable defaults, not guarantees.** The names in `CLOUD_DEFAULTS` and the `slash_commands` section were verified against the live APIs at the dates noted in the source comments, but providers rename, deprecate, and alias-shuffle constantly (see the DeepSeek deprecation and the Grok alias situation above). If a command starts erroring with an unknown-model message, the fix is one line of yaml.
- **Paid backends never bill without keys.** DashScope and Kling are inert until you set their env vars, `auto` image selection never reaches for the paid path, and every cloud slash command fails loudly rather than silently substituting a provider you didn't ask for.
- **Local stays the default.** Nothing in the cloud plumbing changes the primary model — every cloud path here is opt-in, per-chat, and reversible with `/local`.
