- Orchestration: add an opt-in, run-scoped `prometheus.orchestration` middleware pipeline
  (default off; enabled only via `orchestration_middleware.enabled: true` in `prometheus.yaml`)
  providing post-permission advisory hints (repeated identical error loops after 3 failures,
  read-before-edit, and bash sleep-polling loops) with telemetry recording, plus bounded subagent
  report compaction (`<= 4,000` chars inline with workspace-confined `.prometheus/handoffs/` spill
  and automatic cleanup of old files).
