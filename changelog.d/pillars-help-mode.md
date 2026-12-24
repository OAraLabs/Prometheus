- Pillars: Help mode for a local pillar, skills only. With `pillars.shadow.apply: [skill_surface]` (Help on Beacon's
  Pillars page), a turn you started waits at most 0.5 s for the pillar's skill pick; a pick at or above
  `pillars.shadow.skill_min_confidence` (new, default 0.40) of a skill the run may already use is shown to the model
  as a suggestion: the skill's name and description, on your message in that request only. Nothing is saved to the
  conversation, the offered tools and system prompt do not change, and every tool call still goes through the gate
  and approvals. When the pillar's tool pick says a tool this run has already fits (say `message` for "Send 'running
  late' to my Slack"), no skill is suggested. Tool picks and the guard stay record-only: `apply` refuses
  `tool_surface` and `pre_tool_guard`. A shown pick's `hook_calls` row is marked `applied = 1`. The settings API now
  offers `help`; it writes `apply: [skill_surface]`, and Watch writes `apply: []`.
