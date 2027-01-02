<!-- GENERATED FILE — DO NOT EDIT BY HAND.
     Regenerate with:  uv run python scripts/gen_reference.py
     Pinned current by tests/test_generated_reference.py. -->

# Route reference (generated)

Every HTTP route the daemon mounts, read out of the live FastAPI
app. For what each one is *for*, see the curated
[API guide](../guide/api.md) — this file is the complete list, that
one is the explanation.

## Daemon app — 218 paths

| Path | Methods |
|---|---|
| `/` | GET |
| `/api/activity/recent` | GET |
| `/api/approvals` | GET |
| `/api/approvals/grants` | GET |
| `/api/approvals/grants/{grant_id}` | DELETE |
| `/api/approvals/{request_id}` | GET |
| `/api/approvals/{request_id}/approve` | POST |
| `/api/approvals/{request_id}/deny` | POST |
| `/api/artifacts` | GET |
| `/api/artifacts/{artifact_id}` | GET |
| `/api/artifacts/{artifact_id}/state` | DELETE, GET |
| `/api/artifacts/{artifact_id}/state/{key}` | DELETE, PUT |
| `/api/artifacts/{artifact_id}/versions` | GET |
| `/api/artifacts/{artifact_id}/versions/{version_id}` | GET |
| `/api/artifacts/{artifact_id}/versions/{version_id}/restore` | POST |
| `/api/backends` | GET |
| `/api/backends/check` | POST |
| `/api/backends/{name}` | DELETE, PUT |
| `/api/backends/{name}/probe` | POST |
| `/api/backends/{name}/test` | POST |
| `/api/backends/{name}/thinking` | GET, PUT |
| `/api/backends/{name}/thinking/check` | POST |
| `/api/benchmarks/run` | POST |
| `/api/blackboard/board` | GET |
| `/api/blackboard/escalate` | POST |
| `/api/blackboard/interpretations` | POST |
| `/api/blackboard/merge` | POST |
| `/api/blackboard/missions` | POST |
| `/api/blackboard/missions/{mission_id}/amend` | POST |
| `/api/blackboard/pillars` | GET, POST |
| `/api/blackboard/pillars/start` | POST |
| `/api/blackboard/pillars/stop` | POST |
| `/api/blackboard/pillars/{pillar_id}` | DELETE |
| `/api/blackboard/run` | POST |
| `/api/bots` | GET, POST |
| `/api/bots/reload` | POST |
| `/api/bots/{bot_id}` | DELETE, GET, PUT |
| `/api/bots/{bot_id}/browser-session` | DELETE, GET |
| `/api/bots/{bot_id}/browser-session/sign-in` | POST |
| `/api/bots/{bot_id}/disable` | POST |
| `/api/bots/{bot_id}/enable` | POST |
| `/api/bots/{bot_id}/files` | GET |
| `/api/bots/{bot_id}/files/read` | GET |
| `/api/bots/{bot_id}/grants` | DELETE |
| `/api/bots/{bot_id}/grants/{grant_id}/run-mode` | PUT |
| `/api/bots/{bot_id}/run` | POST |
| `/api/bots/{bot_id}/triggers` | GET |
| `/api/bots/{bot_id}/triggers/{trigger_id}` | POST |
| `/api/chat` | POST |
| `/api/chat-project-suggestions` | GET |
| `/api/chat-projects` | GET, POST |
| `/api/chat-projects/{project_id}` | DELETE, GET, PUT |
| `/api/chat-projects/{project_id}/files` | GET |
| `/api/chat-projects/{project_id}/files/{name}` | DELETE, GET, PUT |
| `/api/chat-projects/{project_id}/instructions` | GET, PUT |
| `/api/chat/interrupt` | POST |
| `/api/chat/send` | POST |
| `/api/chat/send-on` | POST |
| `/api/code` | POST |
| `/api/code/{task_id}` | GET |
| `/api/code/{task_id}/diff` | GET |
| `/api/code/{task_id}/inject` | POST |
| `/api/code/{task_id}/pause` | POST |
| `/api/code/{task_id}/resume` | POST |
| `/api/code/{task_id}/stop` | POST |
| `/api/computer/apps` | GET |
| `/api/computer/tasks` | POST |
| `/api/computer/tasks/{task_id}` | GET |
| `/api/computer/tasks/{task_id}/stop` | POST |
| `/api/computer/watches` | GET, POST |
| `/api/computer/watches/{watch_id}` | DELETE |
| `/api/config` | GET |
| `/api/cron` | GET, POST |
| `/api/cron/{name}` | DELETE, PUT |
| `/api/cron/{name}/run` | POST |
| `/api/devices` | GET, POST |
| `/api/devices/{device_id}` | DELETE |
| `/api/devices/{device_id}/activity` | DELETE, POST |
| `/api/devices/{device_id}/activity-start` | DELETE, PUT |
| `/api/devices/{device_id}/computer` | PUT |
| `/api/devices/{device_id}/origin` | PUT |
| `/api/devices/{device_id}/profile` | PUT |
| `/api/devices/{device_id}/push` | DELETE, PUT |
| `/api/documents` | GET |
| `/api/documents/content` | GET, PUT |
| `/api/documents/edit` | POST |
| `/api/documents/suggest` | POST |
| `/api/events/recent` | GET |
| `/api/extensions` | GET |
| `/api/extensions/traces/export` | GET |
| `/api/extensions/{name}/control/confirm` | POST |
| `/api/extensions/{name}/control/intent` | POST |
| `/api/extensions/{name}/status` | GET |
| `/api/extensions/{name}/v1/{subpath:path}` | GET |
| `/api/files` | GET |
| `/api/files/read` | GET |
| `/api/handoffs` | GET, POST |
| `/api/handoffs/agents` | GET |
| `/api/handoffs/egress/{project_id}` | GET, PUT |
| `/api/handoffs/{handoff_id}` | GET |
| `/api/handoffs/{handoff_id}/cancel` | POST |
| `/api/handoffs/{handoff_id}/send` | POST |
| `/api/hello` | GET |
| `/api/identity/challenge` | POST |
| `/api/integrations/computer` | GET |
| `/api/integrations/computer/probe` | POST |
| `/api/lcm/{session_id}` | GET |
| `/api/learning/live-upload` | POST |
| `/api/learning/skill-drafts` | GET |
| `/api/learning/skill-drafts/{draft_id}` | GET |
| `/api/learning/skill-drafts/{draft_id}/accept` | POST |
| `/api/learning/skill-drafts/{draft_id}/reject` | POST |
| `/api/learning/video-ingest` | POST |
| `/api/learning/video-ingest/upload` | POST |
| `/api/mcp/servers` | GET, POST |
| `/api/mcp/servers/{name}` | DELETE, PATCH |
| `/api/mcp/servers/{name}/oauth` | DELETE |
| `/api/mcp/servers/{name}/oauth/complete` | POST |
| `/api/mcp/servers/{name}/oauth/start` | POST |
| `/api/media` | GET |
| `/api/media/generate` | POST |
| `/api/media/providers` | GET |
| `/api/memory/current` | GET, PUT |
| `/api/model` | GET, PUT |
| `/api/model/check-key` | POST |
| `/api/model/thinking` | GET, PUT |
| `/api/model/thinking/check` | POST |
| `/api/models` | GET |
| `/api/models/{preset}/choices` | POST |
| `/api/models/{preset}/choices/{model:path}` | DELETE |
| `/api/network` | GET, PUT |
| `/api/packs` | GET |
| `/api/pair/local` | POST |
| `/api/pair/owner` | POST |
| `/api/pair/owner-codes` | POST |
| `/api/pair/owner-codes/{code_id}` | DELETE, GET |
| `/api/pair/requests` | GET, POST |
| `/api/pair/requests/{request_id}` | DELETE, GET |
| `/api/pair/requests/{request_id}/approve` | POST |
| `/api/pair/requests/{request_id}/deny` | POST |
| `/api/pairs` | GET |
| `/api/paperclip/wake` | POST |
| `/api/pause` | DELETE, GET, PUT |
| `/api/pieces` | GET |
| `/api/pieces/probe` | POST |
| `/api/pieces/{piece_id}` | DELETE |
| `/api/pieces/{piece_id}/approve` | POST |
| `/api/pieces/{piece_id}/deny` | POST |
| `/api/pieces/{piece_id}/ignore` | POST |
| `/api/pillars` | GET |
| `/api/pillars/{pillar_id}` | PUT |
| `/api/profiles` | GET |
| `/api/profiles/active` | PUT |
| `/api/project-file` | GET, PUT |
| `/api/projects` | GET, POST |
| `/api/projects/{project_id}` | DELETE, PUT |
| `/api/providers/keys` | GET |
| `/api/providers/keys/{service_id}` | PUT |
| `/api/providers/xai/oauth` | DELETE, GET |
| `/api/providers/xai/oauth/login` | POST |
| `/api/restart` | POST |
| `/api/search` | POST |
| `/api/sentinel` | GET |
| `/api/sessions` | GET, POST |
| `/api/sessions/{session_id}` | DELETE |
| `/api/sessions/{session_id}/checkpoints` | GET |
| `/api/sessions/{session_id}/checkpoints/{checkpoint_id}` | GET |
| `/api/sessions/{session_id}/checkpoints/{checkpoint_id}/restore` | POST |
| `/api/sessions/{session_id}/checkpoints/{checkpoint_id}/unified-diff` | GET |
| `/api/sessions/{session_id}/computer` | DELETE, GET, PUT |
| `/api/sessions/{session_id}/fork` | GET, POST |
| `/api/sessions/{session_id}/git` | GET |
| `/api/sessions/{session_id}/messages` | GET |
| `/api/sessions/{session_id}/model` | DELETE, GET, POST |
| `/api/sessions/{session_id}/pin` | PUT |
| `/api/sessions/{session_id}/profile` | GET, PUT |
| `/api/sessions/{session_id}/project` | PUT |
| `/api/sessions/{session_id}/purge` | POST |
| `/api/sessions/{session_id}/purge-preview` | GET |
| `/api/sessions/{session_id}/speech` | GET |
| `/api/sessions/{session_id}/title` | PUT |
| `/api/sessions/{session_id}/toolsets` | GET |
| `/api/sessions/{session_id}/waiting` | GET |
| `/api/sessions/{session_id}/workspace` | DELETE, GET, PUT |
| `/api/skills` | GET |
| `/api/skills/list` | GET |
| `/api/skills/{name}` | GET |
| `/api/skills/{name}/pin` | DELETE, POST |
| `/api/soul` | GET, PUT |
| `/api/speech` | GET |
| `/api/speech/backends` | GET, PUT |
| `/api/speech/backends/{backend_id}/test` | POST |
| `/api/speech/event` | POST |
| `/api/speech/settings` | GET, PUT |
| `/api/speech/speak` | POST |
| `/api/speech/transcribe` | POST |
| `/api/status` | GET |
| `/api/stories` | GET, POST |
| `/api/stories/reorder` | POST |
| `/api/stories/{story_pk}` | DELETE, PUT |
| `/api/stories/{story_pk}/dispatch` | POST |
| `/api/stories/{story_pk}/undispatch` | POST |
| `/api/tasks` | GET |
| `/api/tasks/{task_id}` | GET |
| `/api/tasks/{task_id}/stop` | POST |
| `/api/telemetry` | GET |
| `/api/tools/deferred` | GET, PUT |
| `/api/tools/recent` | GET |
| `/api/usage` | GET |
| `/api/wiki/page` | GET |
| `/api/wiki/pages` | GET |
| `/api/wiki/search` | GET |
| `/api/wiki/stats` | GET |
| `/api/workers/approvals` | POST |
| `/api/workers/model` | GET, PUT |
| `/health` | GET |
| `/v1/chat/completions` | POST |
| `/v1/models` | GET |

## Setup app — 10 paths

A separate FastAPI app (`web/setup_server.py`), not the daemon app
behind a flag: the real route surface is deliberately never mounted
in setup mode.

| Path | Methods |
|---|---|
| `/api/hello` | GET |
| `/api/pair/requests` | POST |
| `/api/setup/check-key` | POST |
| `/api/setup/complete` | POST |
| `/api/setup/configure` | POST |
| `/api/setup/detect` | GET |
| `/api/setup/pair` | POST |
| `/api/setup/probe` | POST |
| `/api/setup/status` | GET |
| `/{path:path}` | DELETE, GET, PATCH, POST, PUT |

## FastAPI built-ins — 4 paths

Mounted by FastAPI itself. Listed because they are reachable:
`/openapi.json` publishes the entire surface.

| Path | Methods |
|---|---|
| `/docs` | GET |
| `/docs/oauth2-redirect` | GET |
| `/openapi.json` | GET |
| `/redoc` | GET |
