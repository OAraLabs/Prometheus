# Memory & Reference Libraries

Prometheus separates **Memory** (what the agent learns and writes itself) from **Reference Libraries** (curated, read-only Markdown vaults or documentation folders you attach).

| Concept | Role | Who writes it | Count per instance |
|---|---|---|---|
| **Memory** | Live atomic facts (`memory.db`) + synthesized Markdown wiki (`~/.prometheus/wiki`) | Prometheus (read/write, autonomous) | 1 |
| **Reference Libraries** | Curated Obsidian vaults, docs, or playbooks | You / ingest tools (**structurally read-only** to Prometheus) | 0, 1, or N |

---

## Attaching Multiple Reference Libraries

Configure `libraries:` in `prometheus.yaml` (the legacy single-path `vault.root` key remains backwards-compatible as a `default` library):

```yaml
libraries:
  - name: personal
    path: ~/docs/personal-vault
    description: "Private engineering notes and decisions"
    sensitive: true       # default: true (fail-closed)
  - name: home
    path: ~/docs/home-manuals
    description: "Kitchen-safe appliance manuals and schedules"
    sensitive: false      # explicitly opted in for voice/PTT/glasses origins
```

* **Per-library sensitivity (`sensitive: true` by default):** Every attached library defaults to `sensitive: true` (fail-closed), and so does the single vault set by `vault.root` (set `vault.sensitive: false` to change that). Held origins (`voice_box`, `android_ptt`, `ios_ptt`, `glasses`) may only `vault_search` / `vault_read` libraries explicitly marked `sensitive: false` — enforced on the `vault_search` tool description a held run is offered, both tools' calls, the file tools during a held run (`read_file` is refused and `grep`/`glob` skip a sensitive library's folder), a subagent the held run starts (it is held to the same profile), and `brain` Extension delegation (`exclude_sensitive: true` + client-side hit/neighbor filtering). A held run is never told a sensitive library's name or whether one exists: asking for one by name gets the same answer as a name that does not exist, and that answer lists only the libraries the run may use. **A voice device therefore has no vault access until a library is marked `sensitive: false`.** Two more limits hold on a held run: it gets no passive `brain` recall (the Extension is not called for it), and while any sensitive library is attached it cannot start a shell, a worker or a scheduled job — `bash`, `task_create` (shell and worker), `sessions_spawn` and `cron_create` refuse, since each runs outside the hold (a shell reads files outside the file tools' checks; a worker has every tool; a scheduled job runs later, unheld).
* **Forbidden library paths (links followed, case ignored):** A library may not be, sit inside, or contain: `/`, the home folder or anything above it, credentials and key folders (`~/.ssh`, `~/.gnupg`, `~/.aws`, `~/.azure`, `~/.kube`, `~/.docker`, `~/.oara`, `~/.secrets`, `~/.password-store`, `~/.netrc`, `~/.claude`, `~/.cloudflared`, `~/.local/share/keyrings`, all of `~/.config`), Prometheus's own folders (`~/.prometheus`, its config and data folders), browser and mail profiles (`~/.mozilla`, `~/.thunderbird`, `~/snap`), browser, mail, keychain and app-group folders under `~/Library`, and system folders (`/etc`, `/usr`, `/System` and the like). Anything the read floor refuses (the shell's denied paths) is refused too. A blocklist and not a list of allowed parents: the vault tools give no read the confined shell lacks, because the read floor is checked again on every read, so the list's job is to stop a mistaken configuration, not to be the boundary.
* **A bad entry is left out, not fatal:** an entry with a bad name, a reserved name (`memory`, `default`), a duplicate, no path or a forbidden path is not attached, and the daemon and the CLI both log `Reference library not attached: <why>` and start with the rest. When every entry is bad, no library is attached (the `vault.root` vault is not used in their place).
* **The root is pinned:** each library's folder (and `vault.root`) is recorded when the tools are built at boot, by its resolved path and its device and inode; a folder that has changed since is refused until the daemon restarts. Files are opened without following a link, and the read floor and the forbidden list apply to every root and file, `vault.root` and `PROMETHEUS_VAULT` included.
* **Untrusted data:** every `vault_search` and `vault_read` result (pages, file names, brain hits) comes framed as untrusted reference data between `<reference_data>` delimiters. Inside the text, any spelling of a delimiter (case, `-`, fullwidth, HTML-escaped, split by invisible characters), any chat-template token (`<|im_start|>` and the like) and any tool tag (`</tool_response>`) is neutralised.
* **Lean on-demand lookup:** `vault_search` includes a compact, session-frozen, alphabetically sorted 1-line catalog of visible libraries in its tool description so the model reaches for `vault_search` automatically when it does not know — with zero library content injected into pre-context.
* `vault_search` searches across all permitted libraries by default (tagging every result with `[library:<name>]`) or restricts to a single library with `library="<name>"`.
* `vault_read` accepts an optional `library` parameter and enforces strict path + symlink confinement within that library's root.
* **Library names on local models:** the `library` argument of `vault_search` and `vault_read` carries the same visible names as the catalog, as an enum built in the same step (so the two always match within a run, and a held run's list leaves out sensitive libraries). A local run sends these tools as short entries whose one line of description cuts the catalog; the enum keeps every name there, however many libraries are attached. With no library attached (or only the implicit `vault.root` vault) there is no enum.
* Both tools remain structurally read-only — zero write APIs are imported in `prometheus.tools.builtin.vault`.

---

## Optional `brain` Extension (Fast On-Demand Graph Search)

When you run an out-of-process `brain` Extension implementing `/health`, `/integration/manifest`, `/v1/status`, `/v1/search`, and `/v1/recall`, wire it under `extensions:`:

```yaml
extensions:
  brain:
    url: "http://127.0.0.1:8741"
    kind: brain
    token_env: BRAIN_EXTENSION_TOKEN
    timeout_s: 2.0

memory:
  recall:
    enabled: true                 # existing memory.db passive recall stays enabled
    brain_passive_enabled: false  # default: false (keep pre-context lean; on-demand vault_search only)
    brain_max_chars: 1800
    brain_timeout_s: 0.25
```

* **Active search (`vault_search`):** Delegates to `POST /v1/search` for ~10–15 ms hybrid + graph-neighbor search and fails open to built-in multi-library keyword scanning when unset or unreachable.
* **Passive recall (`MemoryRecall`):** The `memory.db` `# Recalled memory` block is unchanged. Passive `brain` pre-context recall (`POST /v1/recall`) is **disabled by default** (`brain_passive_enabled: false`) to keep turn prompts lean; if turned on, the Extension's text follows the memory block as its own `# Recalled from attached libraries` block, framed as untrusted reference data, and a failure or timeout leaves just the memory block. The call runs in a worker thread, so a slow Extension never stalls other sessions. Held runs (voice devices) get no passive recall.
* **Security:** Reuses the standard Extension registry rules (loopback-only unless `allow_remote: true`, bearer token read from `token_env`). Proxy settings in the environment are ignored for these calls, so the token never goes to a proxy.

---

## Idle-Time `WikiSynthesizer` (SENTINEL AutoDream)

During SENTINEL idle cycles, `WikiSynthesizer` upgrades raw fact dumps in `wiki_root` into structured, deduplicated Markdown pages (`## Summary`, `## Current State`, `## Pinned Notes`, `## Key Decisions & History`, `## Related`):

* **Dirty-entity queue (`facts_hash`):** Skips unchanged entities with zero LLM calls.
* **Deterministic guardrails:** YAML frontmatter, canonical `aliases`, verbatim `## Pinned Notes` (from `manual=1` `/note` rows), and verified `## Related` links are assembled in code — never entrusted to the model.
* **Zone-confined & atomic:** Writes strictly inside `wiki_root/{people,clients,projects,topics}/` via atomic replace that follows no link, holding the wiki compiler's lock; validation or model failures leave the prior page untouched.
* **Configuration (`sentinel:` block):**
  * `wiki_synthesis_enabled`: `false` (default; set `true` to turn it on. It also respects `memory.extraction.enabled: false`)
  * `wiki_synthesis_max_pages`: `3` (default pages synthesized per idle cycle; aborts immediately on `idle_end`)
  * `wiki_synthesis_allow_hosted`: `false` (default). Synthesis runs on the main provider and sends it the memory facts it rewrites. On a hosted main provider it does not start, and the daemon logs why, unless this is `true`. An `openai_compatible` server is local at a home address and hosted anywhere else.
