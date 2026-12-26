- Orchestration: add a modular, opt-in `prometheus.orchestration` middleware pipeline
  (default off; enable via `orchestration_middleware.enabled: true` in `prometheus.yaml`, with
  per-middleware toggles) covering read-before-edit preconditions, consecutive error and
  structured-output retry circuit breakers, bash sleep-polling rejection, read-only default subagent
  capability gating with `WriteIntentContract` opt-in, TTL spawn deduplication, bounded subagent
  handoff compaction (`<= 4,000` chars inline with automatic spill to `.prometheus/handoffs/`),
  background task stall/hard-timeout/session-close watchdogs, git-blob-SHA shared read caching,
  per-file edit budgets, ephemeral worker port/lock leases, 2-second burst notification coalescing
  with coordinator exit gating, and optional `P(__none__)` single-token `logit_bias` suppression on
  OpenAI-compatible/vLLM tool dispatch.
