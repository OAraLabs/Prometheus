- Orchestration: add an opt-in, run-scoped `prometheus.orchestration` middleware pipeline
  (default off; enabled only via `orchestration_middleware.enabled: true` in `prometheus.yaml`)
  providing post-permission advisory hints (2nd-failure error-loop hint and read-before-edit hint on
  failed edits) recorded to `subsystem_runs`, plus fail-open spilling for subagent reports exceeding
  `tool_result_max` (4,000 tokens) to a private temp directory outside git with automatic cleanup.
