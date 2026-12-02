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

* **Per-library sensitivity (`sensitive: true` by default):** Every attached library defaults to `sensitive: true` (fail-closed). Held origins (`voice_box`, `android_ptt`, `ios_ptt`, `glasses`) may only `vault_search` / `vault_read` libraries explicitly marked `sensitive: false` — enforced on the `vault_search` tool description, direct file tools, and `brain` Extension delegation (`exclude_sensitive: true` + client-side hit/neighbor filtering).
* **Forbidden library paths (symlink-resolved):** Attaching `/`, `$HOME` itself, `~/.ssh`, `~/.secrets`, the Prometheus config directory, or any path containing or inside them is refused.
* **Lean on-demand lookup:** `vault_search` includes a compact, session-frozen, alphabetically sorted 1-line catalog of visible libraries in its tool description so the model reaches for `vault_search` automatically when it does not know — with zero library content injected into pre-context.
* `vault_search` searches across all permitted libraries by default (tagging every result with `[library:<name>]`) or restricts to a single library with `library="<name>"`.
* `vault_read` accepts an optional `library` parameter and enforces strict path + symlink confinement within that library's root.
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
* **Passive recall (`MemoryRecall`):** Existing `memory.db` passive recall remains active as-is. Passive `brain` pre-context recall (`POST /v1/recall`) is **disabled by default** (`brain_passive_enabled: false`) to keep turn prompts lean; if explicitly opted in, recalled text is wrapped in `<recalled_reference_data>` untrusted reference framing and fails open to `memory.db`.
* **Security:** Reuses the standard Extension registry rules (loopback-only unless `allow_remote: true`, bearer token read from `token_env`).

---

## Idle-Time `WikiSynthesizer` (SENTINEL AutoDream)

During SENTINEL idle cycles, `WikiSynthesizer` upgrades raw fact dumps in `wiki_root` into structured, deduplicated Markdown pages (`## Summary`, `## Current State`, `## Pinned Notes`, `## Key Decisions & History`, `## Related`):

* **Dirty-entity queue (`facts_hash`):** Skips unchanged entities with zero LLM calls.
* **Deterministic guardrails:** YAML frontmatter, canonical `aliases`, verbatim `## Pinned Notes` (from `manual=1` `/note` rows), and verified `## Related` links are assembled in code — never entrusted to the model.
* **Zone-confined & atomic:** Writes strictly inside `wiki_root/{people,clients,projects,topics}/` via atomic replace; validation or model failures leave the prior page untouched.
* **Configuration (`sentinel:` block):**
  * `wiki_synthesis_enabled`: `true` (default; also respects `memory.extraction.enabled: false`)
  * `wiki_synthesis_max_pages`: `3` (default pages synthesized per idle cycle; aborts immediately on `idle_end`)
