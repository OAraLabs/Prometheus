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

## News: a quiet push when a run ends

`notify: news` in the manifest, or `PUT /api/bots/{id}` with `{"notify": "news"}`, and the owner's phones get one quiet push when a run of this bot ends with something in its chat and nobody was watching. The default is `none`. It needs APNs push (`push.enabled`); `bot_news_push` in the WebSocket's `server_capabilities` says the switch does something here.

- **Which runs:** a routine, a trigger, a watched folder, and a run started with `POST /api/bots/{id}/run`. Not your own chat with the bot, not a run you attend (`"attended": true`), and not work that another bot handed to it, which ends in that bot's own run.
- **Which ends:** a reply, also one cut short by the turn limit. A run that began and then broke off (an error, its time, its budget) sends the push with `"failed": true`. A turn that the agent itself gave up on ends in a reply that says so, and is sent without `failed`. A run that was stopped or paused, said nothing, or never began sends none; one that gave up waiting for the local model never began.
- **When it asked you something:** the run waits for your answer, and until then you have only that request's push. If nobody answers, the request expires, its notification is taken back, and the bot goes on without the answer. The end of that run is news like any other.
- **Who gets it:** each owner device that takes alerts and has no open connection of its own at that moment. Never a chat-only device. No sound, and at most one per bot and device in 30 minutes; a later run in that time sends none. The 30 minutes are kept in memory, so a restart can cost one more push.
- **What passes through Apple:** the bot's id; the id of the chat it wrote in, so also the id of the routine, trigger or folder (`bot:news-curator:routine-morning-digest`) or the `session_suffix` of a REST call; whether the run failed; and the node's public key, as in every push. You chose those ids. Not the bot's name, the chat's title, or any word of what was asked or said. A `session_suffix` that is not 1 to 100 of `A-Z a-z 0-9 _ -` is not sent, and the push then says only which bot.
- **Going back to an older Prometheus:** one that does not know `notify` refuses the manifest, and the bot does not run there. Take the line out first. It is written only when the switch is on.

## Security & Isolation Invariants

1. **Per-bot grants (`B-1`):** Every remembered `Grant` carries an optional `bot_id`. A bot run (`RUN_BOT_ID` or session `bot:<id>:*`) matches **only** grants scoped to that exact `bot_id`. Unscoped daemon grants (`bot_id: None`) never apply to a bot run, and one bot's grant never applies to another bot or to owner chats.
2. **Bidirectional memory, LCM, wiki & prompt isolation (`B-2`):** Bot sessions use the reserved `bot:<id>:<session>` prefix and carry a runtime `BotMemoryScope` (`RUN_BOT_MEMORY_SCOPE` in `prometheus.engine.tool_context`). Isolation is enforced in code in **both** directions:
   - **Bot → main (no pollution):** Cross-session LCM search (`LCMConversationStore.search`/`search_snippets`, `LCMSummaryStore.search`/`search_snippets`), main `MemoryExtractor`, and main `WikiCompiler` (`compile` and `regenerate_all`) exclude `bot:*` sessions and bot-tagged facts so bot data never enters the owner's main memory, LCM recall, or wiki.
   - **Main → bot (prompt & passive recall):** In a bot run, `agent_loop` replaces/strips the daemon's `boot_memory_prompt` so the `# Memory` prompt section contains **only** the bot's own `<workspace>/memory/{MEMORY.md,USER.md}` (or empty) — never the owner's `MEMORY.md` or `USER.md`. Passive `MemoryRecall` is suppressed in bot runs unless the bot is an internal `memory: read_main` bot.
   - **Main → bot (all classified tools — 3-way ratchet):** Every registered tool is classified once in `src/prometheus/tools/bot_memory_access.py` into one of three disjoint sets — `MAIN_MEMORY_TOOLS`, `PATH_SCOPED_TOOLS`, or `MEMORY_NEUTRAL_TOOLS` — ratcheted by test (which also asserts that every tool in `TOOL_PATH_PARAM` belongs to `PATH_SCOPED_TOOLS`):
     - **`MAIN_MEMORY_TOOLS`** (`audit_query`, `memory`, `wiki_query`, `wiki_compile`, `wiki_lint`, `lcm_grep`, `lcm_expand_query`, `lcm_expand`, `lcm_describe`, `vault_search`, `vault_read`, `sessions_list`, `task_list`, `task_get`, `task_output`, `task_stop`, `task_update`) enforce `is_bot_run_context()`:
       - **Daemon security audit log (`audit_query`):** refused in all bot runs (isolated, `read_main`, and malformed `bot:` sessions) so bots cannot inspect owner or cross-bot security gate history or daemon-wide stats.
       - **Isolated bots (`memory: isolated`):** confined strictly to `<workspace>/memory/` (`MEMORY.md`, `USER.md`, `memory.db`, `wiki/`, `lcm.db`) and their own `bot:<id>:*` sessions/tasks. Owner memory, owner LCM sessions/summaries, main wiki, and the Brain Vault are invisible.
       - **Internal `read_main` bots (`exposure: internal`, `memory: read_main`):** may READ main `MEMORY.md`/`USER.md`, main wiki, owner LCM sessions, passive `MemoryRecall`, and Brain Vault (never other bots' sessions), and can **never** WRITE main memory (`memory` writes target only `<workspace>/memory/`, `wiki_query` never files back into main `wiki/queries/`, `wiki_compile` targets only the bot's own `memory.db`/`wiki/`, and `wiki_lint` refuses `auto_fix` on the main wiki).
       - **Fail-closed on malformed `bot:` sessions:** a malformed `bot:` session id (or a bot run without a bound `BotMemoryScope`) receives no memory section in the prompt, no passive recall, zero main-memory reads, and refuses all memory/wiki writes.
     - **`PATH_SCOPED_TOOLS`** (`bash` plus every tool in `TOOL_PATH_PARAM`: `read_file`, `grep`, `glob`, `edit_file`, `write_file`, `notebook_edit`, `lsp`, `download_file`, `image_generate`, `tts`, `video_generate`, `youtube_transcript`, `bb_merge`, `task_create`) are decided by **path** rather than tool name alone:
       - **`SecurityGate` owner-state denial:** in a bot run, `bot_owner_state_denial` (built on the same machinery as `_this_process_state` / `own_state_entries`) denies file-tool paths under `~/.prometheus`, the active config/data/node/pairing dirs, loaded config files, the main wiki, and the Brain Vault — **except** the bot's own validated workspace. Internal `read_main` bots may read **only** the explicit main-memory surfaces (`MEMORY.md`, `USER.md`, main wiki, Brain Vault) — never other bots' workspaces (`~/.prometheus/bots/<other>/...`), raw databases (`data/lcm.db`, `data/tasks.db`, `data/devices.db`), cron files, or owner todos; **no bot ever writes** owner state (even with a relative path, in autonomous mode, or under a remembered grant).
       - **Tree-walk & default-dir guards:** `grep` and `glob` prune disallowed owner-state and cross-bot paths for **all** bots (including `read_main`) when walking a parent directory (e.g., `$HOME`), omitting `root`, or passing an absolute glob pattern; `download_file`, `image_generate` (including blank `output_path`), and `video_generate` refuse writing to default `~/.prometheus/` destinations in bot runs; `todo_write` confines bot to-do files strictly to `<workspace>/memory/todos/`.
       - **`bash` confinement:** `BashTool` runs bot commands under the outside-agent floor (`apply_outside_agent_floor`): on Linux, `bwrap` hides `~/.prometheus`, owner state roots, and `acp.private_paths` behind read-only empty tmpfs mounts, binds only the bot's validated workspace back writable (`rebind_writable`), masks pre-existing untracked/ignored secret-named files (`.env`, `.env.*` excluding `.env.example`/`.env.sample`/`.env.template`, `*.pem`, `*.key`, etc. from `security/secret_files.py`) with a `0444` 0-byte regular file `--ro-bind`, and binds credential-stripped `.git/config` replacements read-only; on macOS, the F1c Seatbelt (`/usr/bin/sandbox-exec`) outside-agent floor enforces the same read hiding, workspace-only write floor (plus a per-call private `TMPDIR`), regex `file-read-data`+`file-write*` hiding for untracked/ignored secret-named files inside the bot workspace, hidden `.git/config` with a read-only sanitized git mirror, and `(deny process-info* (target others))`, and refuses launch whenever secret-shaped variables were present in the daemon's initial launch environment (`KERN_PROCARGS2` guard). Other platforms refuse bot `bash` fail-closed.
3. **Child runs & scheduling stay confined (`B-2`/`B-3`/`B-4`):**
   - **`agent` (`SubagentSpawner`):** any subagent spawned from a bot run is stamped with `session_id = bot:<id>:sub-<agent_id>`, runs inside `bot_run_context` with the exact same `BotMemoryScope`, per-bot grant identity (`RUN_BOT_ID`), and `RUN_EXTRA_CRITICAL` rules, and inherits the bot's workspace `cwd`. Malformed `bot:` runs are refused.
   - **`cron_create` / `cron_delete` / `cron_list`, `sessions_spawn`, and `task_create`:** refused in bot runs (bots declare schedules in manifest `routines` rather than creating daemon cron jobs, and cannot spawn unconfined out-of-process workers or detached background shell/watch/poll tasks).
4. **Internet-facing exposure rule (`B-3`):** A manifest declaring `exposure: internet-facing` is refused at load time unless `memory: isolated`. Workspaces are validated against `/`, `$HOME`, Prometheus shared state/data roots (`~/.prometheus`, `PROMETHEUS_CONFIG_DIR`, `PROMETHEUS_DATA_DIR`, allowing only `<config_dir>/bots/<id>/...`), sensitive host subtrees (case-aware on APFS), and `security.denied_paths`.
5. **Additive-only critical actions (`B-4`):** `extra_critical` merges strictly additively onto the daemon's built-in and owner-configured `CriticalRules`. Keys attempting to remove or exempt critical rules (`remove_critical`, `exempt_critical`, `disable_critical`, etc.) are rejected at load time.
6. **Unattended-eligible model & plan (`B-5`):** Because bots run unattended, `check_unattended_plan_eligibility` consults `prometheus.providers.plans` and refuses any plan marked `terms == "interactive"` (for example, coding or token subscriptions limited to interactive human use).
7. **No bot-to-bot messaging in v1 & Pause Everything (`B-6`):** Bot messages carry no owner authority; v1 refuses bot-to-bot messaging in `sessions_send` and `assert_no_bot_to_bot_message`. `BotRunGuard` checks `pause.check()` before every run and executes inside `pause.run_as_turn(...)`, so Pause Everything refuses new bot turns and cancels active ones.
