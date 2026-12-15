- Permissions & tools: Surface `decision.reason` in denied approval tool results instead of
  returning bare `"Permission denied for <tool>"`, record `"No approver available"` in telemetry
  when `SecurityGate` has no approval queue wired, add an actionable absolute-path hint to
  relative-path refusals, and advertise absolute workspace paths in `write_file` / `edit_file`
  tool schemas. No approval or security decisions are relaxed.
