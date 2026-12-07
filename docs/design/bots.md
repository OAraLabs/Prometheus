# Bots: Packaged Ongoing Personas (`WP-X.48`)

A **Bot** is an ongoing, named persona packaged purely from Prometheus's own open primitives — not a second runtime and not a second security gate.

| Mission vs Persona | Runtime Primitive |
|---|---|
| Finite, multi-agent goal | **Blackboard** (item, workers, artifacts, merge) |
| Ongoing persona with soul, schedule, and isolated memory | **Bot** (`src/prometheus/bots/`) |

## Manifest Schema

Bots are declared as YAML manifests under `~/.prometheus/bots/<id>.yaml` (or `~/.prometheus/bots/<id>/bot.yaml`). The **same manifest schema** supports both deployment shapes:

- **`deployment: light`** — runs inside your shared Prometheus daemon with strict per-bot grant scoping, isolated memory/wiki namespaces, and Pause Everything coverage.
- **`deployment: heavy`** — runs as its own dedicated Prometheus instance (separate process, host, or container) using the exact same manifest format.

### Example 1: Light internal bot (shared daemon)

```yaml
id: news-curator
name: Daily News Curator
soul: ./SOUL.md
profile: research
deployment: light
exposure: internal
memory: read_main          # read-only view of main memory; never writes main memory
workspace: ~/.prometheus/bots/news-curator/workspace
model:
  backend: ollama
  model: qwen3:32b
routines:
  - id: morning-digest
    schedule: "0 7 * * *"
    prompt: "Summarize new items in the feed folder into digest.md."
limits:
  spend_daily_usd: 2.0
  max_turns_per_run: 15
extra_critical:
  tools:
    - web_post
  commands:
    - curl
```

### Example 2: Heavy internet-facing bot (dedicated instance)

```yaml
id: support-concierge
name: Support Concierge
soul: ./SOUL.md
profile: support
deployment: heavy
exposure: internet-facing
memory: isolated           # mandatory for internet-facing bots (read_main is refused)
workspace: /srv/bots/support-concierge/workspace
model:
  backend: qwen
  plan: payg-intl          # metered plan eligible for unattended runs
  model: qwen3.5-plus
routines:
  - id: queue-triage
    schedule: "*/15 * * * *"
    prompt: "Triage incoming support tickets and draft responses for review."
limits:
  spend_daily_usd: 10.0
  max_turns_per_run: 25
extra_critical:
  tools:
    - ticket_close
  paths:
    - /srv/bots/support-concierge/secrets
```

## Security & Isolation Invariants

1. **Per-bot grants (`B-1`):** Every remembered `Grant` carries an optional `bot_id`. A bot run (`RUN_BOT_ID` or session `bot:<id>:*`) matches **only** grants scoped to that exact `bot_id`. Unscoped daemon grants (`bot_id: None`) never apply to a bot run, and one bot's grant never applies to another bot or to owner chats.
2. **Bidirectional memory, LCM, wiki & prompt isolation (`B-2`):** Bot sessions use the reserved `bot:<id>:<session>` prefix and carry a runtime `BotMemoryScope` (`RUN_BOT_MEMORY_SCOPE` in `prometheus.engine.tool_context`). Isolation is enforced in code in **both** directions:
   - **Bot → main (no pollution):** Cross-session LCM search (`LCMConversationStore.search`/`search_snippets`, `LCMSummaryStore.search`/`search_snippets`), main `MemoryExtractor`, and main `WikiCompiler` (`compile` and `regenerate_all`) exclude `bot:*` sessions and bot-tagged facts so bot data never enters the owner's main memory, LCM recall, or wiki.
   - **Main → bot (prompt & passive recall):** In a bot run, `agent_loop` replaces/strips the daemon's `boot_memory_prompt` so the `# Memory` prompt section contains **only** the bot's own `<workspace>/memory/{MEMORY.md,USER.md}` (or empty) — never the owner's `MEMORY.md` or `USER.md`. Passive `MemoryRecall` is suppressed in bot runs unless the bot is an internal `memory: read_main` bot.
   - **Main → bot (all classified tools):** Every registered tool is classified once in `src/prometheus/tools/bot_memory_access.py` (`MAIN_MEMORY_TOOLS` vs `MEMORY_NEUTRAL_TOOLS`, ratcheted by test). Every tool in `MAIN_MEMORY_TOOLS` (`memory`, `wiki_query`, `wiki_compile`, `wiki_lint`, `lcm_grep`, `lcm_expand_query`, `lcm_expand`, `lcm_describe`, `vault_search`, `vault_read`, `sessions_list`, `task_list`, `task_get`, `task_output`, `task_stop`, `task_update`) enforces `is_bot_run_context()`:
     - **Isolated bots (`memory: isolated`):** confined strictly to `<workspace>/memory/` (`MEMORY.md`, `USER.md`, `memory.db`, `wiki/`, `lcm.db`) and their own `bot:<id>:*` sessions/tasks. Owner memory, owner LCM sessions/summaries, main wiki, and the Brain Vault are invisible.
     - **Internal `read_main` bots (`exposure: internal`, `memory: read_main`):** may READ main `MEMORY.md`/`USER.md`, main wiki, owner LCM sessions, passive `MemoryRecall`, and Brain Vault (never other bots' sessions), and can **never** WRITE main memory (`memory` writes target only `<workspace>/memory/`, `wiki_query` never files back into main `wiki/queries/`, `wiki_compile` targets only the bot's own `memory.db`/`wiki/`, and `wiki_lint` refuses `auto_fix` on the main wiki).
     - **Fail-closed on malformed `bot:` sessions:** a malformed `bot:` session id (or a bot run without a bound `BotMemoryScope`) receives no memory section in the prompt, no passive recall, zero main-memory reads, and refuses all memory/wiki writes.
3. **Internet-facing exposure rule (`B-3`):** A manifest declaring `exposure: internet-facing` is refused at load time unless `memory: isolated`. Workspaces are validated against `/` , `$HOME`, Prometheus shared state/data roots (`~/.prometheus`, `PROMETHEUS_CONFIG_DIR`, `PROMETHEUS_DATA_DIR`, allowing only `<config_dir>/bots/<id>/...`), sensitive host subtrees (case-aware on APFS), and `security.denied_paths`.
4. **Additive-only critical actions (`B-4`):** `extra_critical` merges strictly additively onto the daemon's built-in and owner-configured `CriticalRules`. Keys attempting to remove or exempt critical rules (`remove_critical`, `exempt_critical`, `disable_critical`, etc.) are rejected at load time.
5. **Unattended-eligible model & plan (`B-5`):** Because bots run unattended, `check_unattended_plan_eligibility` consults `prometheus.providers.plans` and refuses any plan marked `terms == "interactive"` (for example, coding or token subscriptions limited to interactive human use).
6. **No bot-to-bot messaging in v1 & Pause Everything (`B-6`):** Bot messages carry no owner authority; v1 refuses bot-to-bot messaging in `sessions_send` and `assert_no_bot_to_bot_message`. `BotRunGuard` checks `pause.check()` before every run and executes inside `pause.run_as_turn(...)`, so Pause Everything refuses new bot turns and cancels active ones.
