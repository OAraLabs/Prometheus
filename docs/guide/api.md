# HTTP & WebSocket API

Prometheus exposes two programmatic surfaces: a FastAPI REST server on **:8005** (`src/prometheus/web/server.py`) and a WebSocket bridge on **:8010** (`src/prometheus/web/ws_server.py`) that streams chat and subsystem events in real time. Both are what Beacon (the web/desktop UI) talks to; anything Beacon can do, you can do with curl or a WebSocket client.

[← README](../../README.md)

## Authentication

Every `/api/*` route requires a bearer token:

```
Authorization: Bearer $PROMETHEUS_API_TOKEN
```

- The token is minted automatically on first daemon start (or by the setup wizard) and stored in `~/.config/prometheus/env`.
- Retrieve or invalidate it with the CLI: `oara token show` | `oara token rotate`.
- Requests with a missing or wrong token get a `401 {"error": "unauthorized — set Authorization: Bearer <token>"}`.
- A few routes under `/api/` answer without a token, by design, and each does its own checking: `GET /api/hello` and `POST /api/identity/challenge` (below); the routes a device uses before it has a credential (a pairing request and its poll, and `POST /api/pair/owner` with an owner code, below); on the Mac app install only, `POST /api/pair/local` (same-Mac pairing; it is a 404 anywhere else); and a spawned worker's `POST /api/workers/approvals`. The exact list is `web/public_routes.py`, and a test fails if any other route answers without a token. `GET /health` lives outside `/api/` precisely so external monitors can poll it without credentials, and the JSON API index served at `/` is likewise outside the bearer gate.

Example:

```bash
curl -s http://localhost:8005/api/status \
  -H "Authorization: Bearer $PROMETHEUS_API_TOKEN"
```

## REST reference

All paths below are served on `:8005`. `{id}` placeholders are path parameters.

This section is the **curated** reference — what each endpoint is for and
what its answer means. For the **complete** list, generated from the live
app and kept current by CI, see
[the route reference](../reference/routes.md).

### Status & sessions

| Method | Path | Purpose |
|---|---|---|
| GET | `/` | Unauthenticated JSON API index (service name, version, endpoint list) |
| GET | `/health` | Unauthenticated liveness/staleness probe |
| GET | `/api/hello` | Unauthenticated "is there a Prometheus here" for a device that has no address or token yet. Exactly seven fields and nothing else: `v` (version), `name` (what this Prometheus calls itself: `pairing.display_name`, else the computer's name), `agent` (the assistant's name), `fp` (first 16 hex characters of the SHA-256 of the instance key's public half; empty until the key exists, a display hint and never a trust anchor), `pair` (how a client can join: `token`, `code` in setup mode, `none` when the daemon has no token) `tls` — **whether the port this request arrived on speaks TLS**, so the same route answers `true` from `:8006` and `false` from `:8005` — and `ic`, the highest identity-challenge version the daemon speaks (`2` from 0.9.21; `0` in setup mode, which has no challenge route; absent before). `ic` is a hint a relay can edit, so a client that needs v2 asks for it and checks the answer. No CORS headers; a request with an `Origin` header (a web page) is refused with `400 browser_not_allowed`; 60 requests a minute per peer address (never `X-Forwarded-For`), then `429` with `Retry-After`; never cached. Served in setup mode too. Contract: `docs/PAIRING-APPROVAL-API.md`. |
| POST | `/api/identity/challenge` | Unauthenticated, so a paired client can check which Prometheus it reached **before** it sends its token. Body `{"v": 1, "nonce": <base64url of exactly 32 random bytes>}`; answer `{v, instance_id, node_pub, tls_spki_sha256, signed_at, sig}`, where `sig` is the node key's Ed25519 signature over six lines, each ending in a newline: `prometheus-identity-challenge/v1`, `nonce=<as sent>`, `instance_id=<uuid or empty>`, `node_pub=<base64>`, `tls_spki_sha256=<hex or empty>`, `signed_at=<seconds>`. `tls_spki_sha256` is the served certificate's SPKI digest on the TLS port and `null` on the plain one. Over TLS the signature binds the node key to the channel; over a plain listener it proves the real instance is reachable, not that nothing sits in between. `400 bad_nonce`, `503 no_node_key` before first run (the route never makes the key), and hello's limits: no `Origin`, 60 a minute per peer shared with hello, never cached, no cookie. Stateless. **Version 2 (0.9.21), for a client that has no pin yet or talks plain HTTP:** body `{"v": 2, "nonce": ..., "host": <the host you dialled>}`, where `host` is canonical: ASCII, lowercase, no port, no brackets, no trailing dot (an IPv6 address in its compressed lowercase form, e.g. `::1`; no zone id, and an IPv4-mapped address is not accepted: dial the IPv4 form). The answer is `{v: 2, instance_id, node_pub, tls_spki_sha256, host, signed_at, sig}`, and `sig` covers **seven** lines: `prometheus-identity-challenge/v2`, `nonce=`, `instance_id=`, `node_pub=`, `tls_spki_sha256=`, `host=<as sent>`, `signed_at=`. The daemon answers only for its own names: `400 bad_version` (`v` is anything but the integer 1 or 2, so `1.0` and `"1"` are refused; leaving `v` out still means 1), `400 bad_host` (not canonical), `400 host_mismatch` (`host` is not the request's `Host` header), `421 host_not_mine` (not loopback, not the local address the connection arrived on, not this machine's name or `<name>.local`, not the `prometheus-<id>.local` name it advertises over mDNS, and not listed under `web.identity_hosts`). It never answers a v2 request with a v1 signature. **A client that requires v2 must check that the answer's `v` is 2, that `host` is what it dialled, and that the signature verifies over the v2 lines;** an answer with `v: 1` means an old daemon or a relay that downgraded the request, and it must not send its token. v1 requests and answers are unchanged. **Limits:** the binding stops a relay that is reached at its own address or name. A party on the path of the daemon's real address (spoofing its name or IP) answers under the daemon's own name and passes, which only the certificate pin stops. Names are the weaker half: anyone on the network can answer mDNS or LLMNR for `<name>.local` or a bare name, so **a client that dials a discovered address should dial the IP address discovery gave it**, not the name. The port is not signed, so a forwarder on the daemon's own address at another port (a hostile user on a shared machine) also gets a signature. |
| POST | `/api/restart` | Operator only. Answers `202 {"restarting": true}`, then the daemon shuts down gracefully and starts again in the same process (it re-execs its own command line), so a saved setting such as the network mode takes effect without anyone touching the machine. Every socket drops; wait for `GET /api/hello` to answer with the same `fp`. `503 restart_unavailable` from a process that was not started as the daemon. The restart runs with the environment the daemon first started with, so the env file is read again (a rotated token takes effect). Refused to a web page: an `Origin` header is `400 browser_not_allowed`. |
| GET | `/api/status` | Model, uptime, tools, memory, subsystem states — plus `node_pub` (the node's Ed25519 public key) and `instance_id` (the vault's UUID), both `null` until identity exists, and `name` and `fp`, the same values `GET /api/hello` answers (`fp` is `""` until the instance key exists). Bearer-gated deliberately; `/health` never carries identity. `paused`: `null`, or `{since, by, reason}` while everything is paused (`PUT /api/pause`) |
| PUT | `/api/pause` | Pause everything. Operator (the API token or an owner device); a scoped device gets `403 operator_only`. Body `{reason?}`. Writes the state to disk first, withdraws every pending approval, cancels every turn running in the daemon (the WebSocket, the REST chat routes, `/v1`, Telegram, Slack and Discord), stops desktop tasks, tasks and workers, and pauses (keeps) every coding run. A worker or coding run, a process of its own, also stops at its next round, and one that cannot reach the pause file's folder counts as paused. A pause stops what the daemon runs: a process the model has already detached from its shell (`nohup`, `setsid`) is outside it, and a process the model starts itself can be pointed at another pause file. Answers `{paused: true, since, by, reason, persisted, stopped: {turns, desktop_tasks, tasks, coding_runs, approvals_withdrawn}}` and broadcasts `paused_changed` `{paused, since}` (who and why are on `/api/status`). A new pause also pushes one alert, "Prometheus paused" with who paused (never why, and no category), to each owner device with no live connection; a second call pushes nothing. `oara doctor` has a Pause row. The pause holds even if the file cannot be written; `persisted: false` then says it will not survive a restart. Idempotent: a second call is the same pause (same `since`). While paused, `POST /api/chat/send`, `POST /api/chat`, story dispatch, the Paperclip wake `/v1/chat/completions`, `POST /api/code`, `POST /api/computer/tasks` and `POST /api/cron/{name}/run` answer `423 {"error": "paused", since, detail}` (plus `by` and `reason` for an operator) and keep nothing; a cron job that falls due is skipped (status `skipped`, its next run moves on); no desktop task starts from any door (Telegram's `/computer yes` included); side model calls (titles, summaries, memory extraction, the curator) are not made; the WebSocket send gets an `error` frame of kind `paused`; reads and every stop route still work, and no slash command runs over the WebSocket. Survives a restart; an unreadable pause file means paused. `pause.json` is in the trusted-state floor, so the agent's shell cannot write or remove it (the gate, Seatbelt on macOS, the AppArmor profile on Linux; an installed AppArmor profile must be reloaded to get the rule) |
| GET | `/api/pause` | Whether everything is paused: `{paused, since}`. Any valid credential, scoped devices included; never who or why (those are on `/api/status`, operator-only) |
| DELETE | `/api/pause` | Resume. The owner can also pause and resume from their own Telegram (`/pause [reason]`, `/resume`); nobody else can use those commands. **A person only**: a device carrying the person mark, which the owner sets in their own Telegram (`/person allow <device id>`, removed with `/person disallow <device id>`, listed with `/person`). The mark does nothing but allow resume: it is not the computer-use mark, no REST route sets it, and a held device cannot carry it. Anything else gets `403 person_required`: the API token, an open daemon, and any device without the mark, an owner device included (the token can mint one on this machine). Mark a device that is NOT on the daemon's own machine (your phone, say): a client on that machine keeps its token where the agent's shell could reach it if a floor were down, and the mark would then let the agent resume. Starts nothing: interrupted turns stay interrupted, coding runs stay paused until resumed one by one (`/api/code/{id}/resume`) |
| GET | `/api/packs` | Discovered packs with load/refuse state, refusal reasons, quarantined-draft ids, and panel declarations. `wired: false` means the pack loader didn't run this boot (the bare `web` entrypoint), distinct from "no packs installed" |
| GET | `/api/mcp/servers` | MCP server cards: transport summary, **probed** health (a dead subprocess reads unhealthy, never as empty success; a connector whose server went away or refused a call reads `failed` with the reason until it is switched off and on, or the daemon restarts), tool inventory, `allowed_tools`, `env_names`, `header_names`. Credential values (`env`, `headers`) never appear — write-only, the provider-keys stance |
| POST / PATCH / DELETE | `/api/mcp/servers[/{name}]` | Manage REST-owned servers (persisted in `data/mcp_servers.json`, applied to the live runtime — the response's `applies` says `live` or names why not). Servers from `prometheus.yaml` are read-only here (409): the daemon never writes the operator's config file |
| GET | `/api/media?path=` | Stored image bytes by reference (the `source_path` in an image block). Path must RESOLVE under the image cache root — symlinks and `..` included; anything else is a 403. 404 for an evicted file, so clients fall back to the description placeholder |
| GET | `/api/sessions` | List sessions — durable-first, so the list **survives daemon restarts** |
| POST | `/api/sessions` | Create a session (optional `{"gateway": ...}` body) |
| GET | `/api/sessions/{session_id}/messages` | Message history (`?since=<message_id>` for incremental sync) |
| GET | `/api/sessions/{session_id}/waiting` | The session's unanswered messages: `{session_id, running, waiting, held}`, the `turn_waiting` frame's payload ([Waiting and held messages](#waiting-and-held-messages)) |
| DELETE | `/api/sessions/{session_id}` | Forget a session (durable tombstone — see below) |
| GET | `/api/config` | Effective config (secrets redacted) |
| GET | `/api/sessions/{id}/purge-preview` | What a purge would remove, without removing anything: the chat's `messages` count, its forks (`branches`), and what the assistant learned from it under `derived`: facts learned only from this chat (removed, each with a `reason`), facts another chat also supports (kept, minus this chat as a source), `/note` facts tied to the chat (`notes_kept`: they stay), the wiki and insight pages that follow, and filed answers left for you to review. `?forget_notes=true` previews the purge that also forgets those notes. Lists are capped at 200 with the true `totals`; `not_covered` says what a purge does not reach. Operator only |
| POST | `/api/sessions/{id}/purge` | `{"confirm": "<session_id>", "forget_notes": false}` — irreversible; `forget_notes` is optional, defaults to `false` (your `/note` facts stay) and must be a boolean (anything else is a 400 and nothing is purged). Retracts what was learned from the chat first, then deletes the chat from the database file (not just hides it); the response carries `purged`, `derived` and `branches`. If the retraction fails nothing is purged (500). Without a running memory store it still purges and says `derived.available: false`. Operator only |
| GET | `/api/sessions/{id}/workspace` | The session's working directory and its source (`session` or `daemon`), plus the daemon's cwd and configured workspace roots |
| PUT | `/api/sessions/{id}/workspace` | Bind a working directory: `{"path": "/abs/dir"}`; blank clears. Refused unless absolute, an existing directory, not `/`, not under `security.denied_paths`. **The gate follows the session:** from the next turn this is the conversation's write boundary (`write_file`/`edit_file`, bash's lock and write floor), where relative paths resolve, and where its instruction files (PROMETHEUS.md, CLAUDE.md, AGENTS.md, …) are read |
| DELETE | `/api/sessions/{id}/workspace` | Clear it — the session follows the daemon again |
| GET | `/api/sessions/{id}/git` | Owner only (a scoped device gets `403 operator_only`). What git says about the session's bound work folder, read-only: `{v: 1, kind: "state" \| "none" \| "unreadable", top, state: {branch, commit (7 hex), upstream, ahead, behind, staged, unstaged, untracked, conflicted, changed, operation}, truncated, pr, read_at}`. `none`: no work folder, not in a repository, or no git; `unreadable` carries `why`: `unsafe_here`, `too_slow`, `too_big` or `not_read` (a repository that borrows another's history, or one git could not read). `pr` is `{number, state: open\|merged\|closed, draft, mergeable, checks, url}` or null, from `gh` on this computer (github.com remotes only; null without `gh` or a sign-in). No file names, diff, commit message or remote address is ever in the answer. `ETag` / `If-None-Match` give `304`. See "Git status of a work folder" below |
| GET | `/api/sessions/{id}/toolsets` | Which groups of tools the chat's **next run** is offered, read-only. The operator (the API token or an owner device) for any session; a scoped device for its own sessions only (another's is the `404 unknown session` of a missing one). `{session_id, applies: "next run start", groups: [{id, label, enabled, source, tools: [{name, read_only, enabled}], reason}]}`. First-party groups (`source: "default"`, always listed, in this order): `files`, `shell`, `tasks`, `cron`, `web`, `memory`, `messaging`, `media`, `agents`, `planning`, `skills`, `coding`, `symbiote`, `system`; every registered tool is in exactly one, and one no group knows (a plugin) is in `other`. Each MCP server is a group `mcp:<server name>` (`source: "mcp"`). `enabled` is decided by the same function a run starts with: a tool is on when it is registered and the run's profile permits it, after a hold on the chat's device, the capability set of a voice origin the device is marked with, the chat's own profile, or the active one. Deferred loading and a profile's `max_tool_schemas` change how a tool is described to the model, not whether the run may use it, and the permission mode changes whether a call asks first, so none of them turns a tool off here. A group is on when any of its tools is. `reason` is a sentence when a group is off (`null` when on): the profile leaves the tools out (its name only to the operator), nothing in the group is registered here, or for MCP `server not connected`, `server failed to connect`, `server is still connecting`, `server is turned off`, `MCP is not running on this daemon`, `none of its tools are in allowed_tools`. `read_only` is the tool's own declaration for any call (`false` when it depends on the arguments). Never in the answer: arguments, schemas, paths, commands, environment, or a server's address or error detail. `503 unavailable` when no agent loop runs. The answer is the session's owning device's next run (for a session the operator itself started, the operator's). With `tools.deferred_loading.local_catalog: names` and a profile that leaves out `tool_search`, a deferred tool reported `enabled` is callable but not described to the model. Advertised by `toolsets` in `server_capabilities` |
| GET | `/api/sessions/{id}/checkpoints` | The session's file checkpoints, newest first — one per turn, taken before any tool runs, only for sessions with a workspace |
| GET | `/api/sessions/{id}/checkpoints/{cid}` | The checkpoint's files, what was skipped (too large), and what a restore would change now (`changed`, `deleted`, `added`, `unchanged`) |
| POST | `/api/sessions/{id}/checkpoints/{cid}/restore` | `{"confirm": "<cid>", "dry_run": false}` — rewrites changed/deleted files from the checkpoint and removes files created since; names every path. `dry_run` reports without touching anything. Naming the checkpoint twice is the confirmation |

Session semantics worth knowing:

- **`GET /api/sessions` enumerates from the durable LCM store first**, then overlays the in-memory working set. Each row carries a `live` field: `live: true` means the session has an in-memory working set right now; `live: false` means it was restored from durable history after a restart — its full history is still servable via the messages route, but the working context starts fresh on the next message.
- **`DELETE` writes a durable tombstone**, not just an in-memory clear: the session disappears from the index and stays hidden across restarts, but the append-only LCM rows are left intact — and **newer activity revives it** (a stable gateway id that speaks again resurfaces).
- **`POST /api/sessions` stamps the origin gateway into the id.** Session ids follow the `<gateway>:<id>` convention (`telegram:123`, `desktop:<uuid>`); this route defaults to `desktop` and accepts an optional `{"gateway": "..."}` body key — 1–32 chars of `[A-Za-z0-9_-]`, no colons. A present-but-empty `gateway` is a 400, not a silent default.
- **A scoped device token (an approved device) is default-deny.** It may use hello, its own device (list itself, sign out, push and live-activity registration), chat, its own sessions, and see and deny the tool calls of its own sessions. It never approves one (403): only the owner approves. Every other route is `403 operator_only`: cron, provider keys, config, grants, files, MCP, stories, projects, `/v1/*` and the rest. In chat it may run `/help` and the commands on its own session; any other slash command is refused in the reply. Its turns run under their own session id in the gate's untrusted class: the exfiltration check and the network/install approval patterns apply to them, as they do to any turn that is not the owner's at the keyboard. The global token and an **owner device** are the operator and keep everything; a device an operator **marked for computer use** additionally reaches the computer routes. Marking (`PUT /api/devices/{id}/computer`, `{"computer": true}`) is a person's act: a marked device, or Telegram's `/computer allow`; the API token never marks. A device may remove only its **own** mark (`{"computer": false}`); removing another device's takes Telegram's `/computer disallow <device id>` or the API token, so a device marked a minute ago cannot strip the owner's (403 `only_own_mark`). The list is `web/route_access.py`, and a test fails if a registered route is in no class.
- **An upload-only device is the browser extension's credential.** `POST /api/devices` with the master token and `{"name": "recorder", "upload_only": true, "extension_id": "<32 letters a to p>"}` mints a token that may call `POST /api/learning/live-upload` and nothing else: every other route, including a chat client's, is `403 upload_only`, and the WebSocket refuses it. What it uploads waits as a skill draft until the owner accepts it. `GET /api/devices` shows `upload_only` and `extension_id`. Revoking the device removes both its token and its CORS origin.
- **A studio-only device is OAra Studio's credential.** Only the master token mints it: `POST /api/devices` with `{"name": "OAra Studio", "studio_only": true}`. Combining it with `owner` or `upload_only` is `400`. The token may call exactly `GET /api/media/providers` and `POST /api/media/generate`. Every other route, including a chat client's and the speech routes, is `403 studio_only`. The WebSocket and `/acp` refuse it, and so does a loopback-port browser origin. Each media request it makes is charged an estimate before the provider is called: `web.studio_device.image_usd` per image (default `0.10`), and `web.studio_device.video_second_usd` per second of video (default `0.75`), counting the length the provider will actually make. A request that would take the device's total for the UTC day over `web.studio_device.daily_cap_usd` (default `5.0`) is `429 daily_spend_cap`, and nothing is sent to the provider. The estimate prices each provider's default model, so a request from this device that names any other `model` is `400 model_not_allowed`. A charge is never refunded, because a provider that failed may still have billed. A cap set to anything but a number of 0 or more, including a blank value, refuses every metered request. The owner's own credentials are never metered. The device gets upstream status codes and fixed error codes, but not the provider's error text or the daemon's internal error messages. `GET /api/devices` shows `studio_only`, and the owner revokes it with `DELETE /api/devices/{id}`.
- **CORS has no wildcard, and a web page cannot drive the owner's routes.** A web page may read the API only from an origin listed in `web.cors.allowed_origins` (an exact `scheme://host[:port]`). Setting `web.cors.allow_loopback_ports: true` (default `false`) additionally allows canonical loopback origins (`http(s)://127.0.0.1[:port]`, `localhost[:port]`, `[::1][:port]` — for embedded WebViews such as a companion app's bundle on ephemeral loopback ports) **strictly for enrolled scoped device tokens** (the master API key, owner devices, and auth-off mode are refused with `403` on REST and closed `4403` on WebSocket with zero frames) and **strictly on non-approval scoped-device routes** (`/acp`, approvals, uploads, `OPERATOR_ONLY`, and `MARKED_DEVICE_ALLOWED` routes are refused on both preflight and actual requests, and `chat_upload` is refused over WebSocket). Explicitly listed origins in `web.cors.allowed_origins` and the daemon's own dashboard origin (`own_ui_origin`) keep their normal behaviour. A registered extension (`chrome-extension://<id>` for an id in `web.cors.extension_ids` or a live upload-only device) is allowed on `POST /api/learning/live-upload` only, including its preflight, which passes the bearer check for that route and origin alone. Any other origin gets no CORS header; a `*`, `null` or a path in the list is ignored with a boot WARNING. Because a form POST needs no preflight, the routes that matter refuse an `Origin` themselves: accepting or rejecting a skill draft is `400 browser_not_allowed` from any page (the owner's app sends no `Origin`), and an upload is refused with the same answer unless its origin is a registered extension. The WebSocket bridge does the same at the handshake, with auth on or off: no `Origin` is unchanged; a listed page is allowed; the daemon's own pages are allowed without being listed (`http://<own name>:<web.api_port>`, `https://<own name>:<web.tls_api_port>`, and the `web.tailscale` page, where an own name is a loopback name or address in any form, this machine's names, the address the socket arrived on, or a `web.identity_hosts` entry), which is what keeps the shipped dashboard's live stream connected; and `null`, an unlisted page (another port on localhost included, unless `allow_loopback_ports: true` with a scoped device token) or an extension is closed with 4403. Apps that are not web pages (Beacon's main process, iOS, the CLI) send no `Origin` and are not affected.
- **Recordings waiting for the owner are capped.** `learning.live_recorder.max_pending_drafts` (default 25): past it an upload is `429 too_many_drafts` until some are accepted or rejected. A rejected or failed upload keeps no archive on disk. Draft ids carry 64 random bits.
- **A device token sees only its own sessions.** The global token (`PROMETHEUS_API_TOKEN`) sees and manages every session; a per-device token (`POST /api/devices`) sees and manages the sessions that device created — through `POST /api/sessions`, or by being first to send to, upload into, or switch to an id that exists nowhere — and nothing else. That covers the session list, history, search, `/api/events/recent`, every `/api/sessions/{id}/…` route, and the WebSocket (`switch_session`, `send_message`, and which frames a socket receives, whatever it subscribed to). A session that is not the device's answers `404 {"error": "unknown session"}`, exactly as a missing one does. A device cannot take an id in a namespace the daemon writes into (`telegram:…`, `slack:…`, `discord:…`, `cli:…`, `api:…`, `coding:…`). A device can revoke only itself (`DELETE /api/devices/{its own id}`; another id is a 403) — except an **owner device**, the person's own (see Same-Mac pairing, and Owner codes for another computer), which is operator-equivalent and sees all sessions. Revoking a device also closes its open WebSocket (4401). Sessions that existed before this rule belong to the operator. What it does not cover is listed in [docs/contracts/device-scoping.md](../contracts/device-scoping.md).

### Pairing a new device

A device with no token asks to join, and the owner approves it on a device they already use. Reference, as built (routes, fields, statuses, expiry, the owner grant): [`docs/reference/pairing-join-requests.md`](../reference/pairing-join-requests.md). Design contract: `docs/PAIRING-APPROVAL-API.md`. The three requester routes are public (see Authentication) and take no bearer token; the three operator routes need `identity.is_operator` (the global token or an **owner device**), and answer a scoped device **403** `operator_only`, not 401: a 401 tells a client its token is dead.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/pair/requests` | **Public.** `{device_name, platform, public_key, match_code_version?}`; `match_code_version: 2` asks for the code that also covers the node key (contract 4.4). The answer adds `match_code_version`, `instance_id` and `node_pub`; the key is 32 raw X25519 bytes as unpadded base64url. Returns `request_id`, `poll_secret`, a 4-digit `match_code` to compare with the one on the new device's screen, `instance_public_key`, `expires_at`, `ttl_seconds`, `poll_interval_seconds` and `notified`. Limits per TCP peer: 1 pending, 3 pending overall, 10 an hour (429 with `reason`, `retry_after_seconds` and `Retry-After`); body at most 4 KiB; `Origin` refused. 403 `pairing_unavailable` in setup mode, with no token set, or when `pairing.requests_enabled` is false; 503 `identity_unavailable` without an instance key. |
| GET | `/api/pair/requests/{id}` | **Public**, with the poll secret in the `X-Pairing-Secret` header (never the URL). `pending` (with `expires_at` and a `notified` that only goes false to true: once a channel took the event, or an operator has been connected at any point while it waited), `denied`, `expired`, `canceled`, `delivered`, or `approved` with `device_id`, `sealed` (`alg`, `ephemeral_public_key`, `nonce`, `ciphertext`), `endpoints`, `tls` and `approved_at`. `endpoints` are where the new device connects back, from the `Host` it used: over the TLS listener (home-network mode) `https` for REST and `wss` on the TLS WebSocket port (`web.tls_ws_port`, default 8011), with `tls` carrying the SPKI pin; a plain request gets `http` / `ws` on the plain ports and `tls: null`. The daemon decides which listener a request came in on, not a header. An unknown id, a wrong secret and another request's secret are one identical 404; five wrong secrets a minute spend that source's budget for wrong guesses (429 `bad_secret`, per TCP peer address; the right secret is never refused for it); polling faster than once a second is 429 `poll_too_fast`. |
| DELETE | `/api/pair/requests/{id}` | **Public**, with the secret. Cancels while pending; once approved it acknowledges receipt and wipes the sealed blob. 204. |
| GET | `/api/pair/requests` | Operator. Who is waiting: `request_id`, `device_name`, `platform`, `source_ip`, `match_code`, `created_at`, `expires_at`, `ttl_seconds`. |
| POST | `/api/pair/requests/{id}/approve` | Operator. Optional `{name, match_code}` and **nothing else**: any other key, `owner` included, is a 400, so no client can believe it granted more than an ordinary scoped device. A retyped `match_code` that differs is 422 `code_mismatch`; 409 `not_pending` names the winner; 410 `expired`. The response carries no token. |
| POST | `/api/pair/requests/{id}/deny` | Operator. |
| GET | `/api/network` | Operator (a scoped device is `403 operator_only`). What the daemon is listening for: `mode` (`this_mac`, `home_network` or `open`: what it is *running* as), `bind`, `bind_source` (`flag`, `env`, `config`, `default`), `tls` (`{enabled, spki_sha256}` — `enabled` while the TLS listener actually serves the LAN, and then `spki_sha256` is the **full** SHA-256 of the instance key's SPKI that the certificate is made over; `/api/hello`'s `fp` is that value's first 16 hex characters, so a client can match what it discovers to what it pinned), `advertising` and `advertising_reason` (mDNS `_prometheus._tcp`: only in `home_network` mode, only with the optional `discovery` extra installed; `{code, message}` or `null`), `applied` (`live`, or `on_restart` when the config file says something else than what is running, with `pending_mode`), `warnings` (a list of `{code, message}`: plain HTTP on the LAN, a switch that cannot work, a saved change waiting; the code is stable, the English is the fallback) and `can_change` (true only for an operator when nothing outside the file fixes the bind: whether to show the control at all). An install that predates the setting is reported `open`, never dressed up as home network. |
| PUT | `/api/network` | Operator (a scoped device is 403 `operator_only`). `{"mode": "this_mac"}` or `{"mode": "home_network"}` and nothing else. It **saves** the choice into the config file (comments kept, edit verified, write atomic) and answers `applied: "on_restart"`: the listeners are bound at start, so it takes effect on the next restart — which `POST /api/restart` (below) can do without anyone touching the machine. 409 `tls_unavailable` for `home_network` when this daemon has no instance key to make the certificate over and `network.allow_plaintext_lan: true` is not in the file (the API never writes that line — plain HTTP on the LAN stays a deliberate opt-out); 409 `would_lock_out` for `this_mac` from a caller that is not on this machine (it would cut that caller off after the restart); 409 `bind_overridden` when `--bind` or `PROMETHEUS_WEB_BIND` fixes the address; 409 `no_config_file`; 500 `persist_failed` with the file untouched. |
| GET | `/api/model` | Operator (a scoped device is `403 operator_only`). The daemon's own provider, model and key, for a "fix my setup" screen. `running` and `saved` are `{provider, model, api_key_env, kind}` (`kind` is `cloud` or `local`; `saved` is what a restart brings back, with `PROMETHEUS_PROVIDER` / `PROMETHEUS_MODEL` laid over the file), `pending` and `applied` (`live`, or `on_restart` when `saved` differs from `running` or a new key was saved that the running provider does not hold), `key` (`{env, present}`: whether a key is held, never its value), `providers` (every provider `PUT` accepts, with its `default_model`, `api_key_env`, `key_present` and whether its key is `checkable`), `warnings` (`{code, message}`: `restart_required`, `model_overridden` when an environment variable outranks the file) and `can_change`. |
| PUT | `/api/model` | Operator. Change the provider, model or API key after setup: `{"provider", "model"?, "api_key"?, "check"?}`. Cloud providers only (the ones setup offers); there is no `base_url` and one is a 400. It **saves** (config file edited as text, comments kept, edit verified, write atomic; the key goes to the 0600 env file, never the yaml) and answers `applied: "on_restart"`: the provider is built at start, so it takes effect on `POST /api/restart`. Switching provider blanks the old vendor's inline `api_key`, `base_url` and `base_url_env` (they would send the old key to the new vendor), sets the key variable and, unless `model` is given, the new provider's default model, and moves `context.effective_limit` to the new provider's unless it was tuned. The key is checked first (same check as `/api/setup/check-key`, unless `"check": false`; with no `api_key` the one already held is checked): a refused key is `400 key_rejected` with `key_check` and nothing is written; `no_credit` and `unreachable` are saved with a `key_no_credit` / `key_unchecked` warning. The answer is `GET`'s plus `changed` (the file changed), `key_saved` and `key_check`. Refusals are `{error, detail}` and write nothing: 400 `invalid_request`, `unexpected_base_url`, `unsupported_provider` (a local server is set up with `oara setup`), `bad_model`, `invalid_key`, `cloud_key_missing`, `key_rejected`; 409 `model_overridden` (`source` names the variable) and `no_config_file`; 500 `persist_failed`. |
| POST | `/api/model/check-key` | Operator. `{"provider", "api_key"?}` → the `/api/setup/check-key` answer (`ok`, `bad_key`, `no_credit` or `unreachable`). With no `api_key`, checks the key the daemon already holds for that provider (400 `cloud_key_missing` if none). Same fixed destinations, no `base_url`, no redirect, and the key appears only in the provider's auth header. |
| GET | `/api/model/thinking` | Operator. Does the main model think before it answers? `thinking` (`auto`, `on`, `off`) and `source` (`config`, `default`, or `suppress_thinking` for the older line); `switch`, what is known about this model: `works`, `always_on`, `always_off`, `refused`, `unknown`; `default` (`on` or `off`: what it does when it is asked for nothing) and `chats_think` (what a chat gets now), both `null` while unknown; `checked_at`; `model`; `machine` (the saved machine it runs on, or `null`); `reason` with an English `detail`; `available` (`false` for a cloud model); `restart_needed` (always `false`). Asks no model anything. |
| PUT | `/api/model/thinking` | Operator. `{"thinking": "auto" \| "on" \| "off"}` and nothing else; the same answer as `GET`. Saved in the config file and used from the next message on. When the main model runs on a saved machine, both get it. 409 `no_thinking_switch` (a cloud model), `no_config_file`, or `restart_first` (another main model waits for a restart). |
| POST | `/api/model/thinking/check` | Operator. Finds out now whether the switch works: up to three short questions, up to 60 s. The same answer plus `checked`. `false` means it was not done, and `reason` says why: `not_loaded` (it never loads a model), `not_home`, `paused`, `no_answer`, `unclear`. |
| GET / PUT | `/api/backends/{name}/thinking` | Operator. The same for a saved machine, also while it is switched off. 404 `unknown_backend`. Every row of `GET /api/backends` carries the same object as `thinking`. |
| POST | `/api/backends/{name}/thinking/check` | Operator. The same check for a saved machine. |
| GET | `/api/pillars` | Operator (a scoped device is `403 operator_only`). The Pillars settings page (capability `pillars`): `{"pillars": [...]}`, one object per configured pillar with `id`, `name`, `mode` (`off` / `watch` / `help`), `modes_available`, `state` (`not_set_up`, `off`, `idle`, `starting`, `running`, `stopped_after_errors` with a plain-sentence `state_detail`), `version` and `model` (what the pillar's hello said; `null` until it has started once), `local_only` (it declared loopback-only), `reads_messages` (`pillars.shadow.content`), `applies` (`"next message"`) and `stats`: seven days of counts from `hook_calls` joined to `tool_calls` on `turn_id` (skills and tools `decisions`/`picked`/`used`, guard `checked`/`flagged`, `median_ms`, `errors`), `null` when nothing is recorded. Counts only: no message text and no skill or tool names. The pillar's command line is never returned |
| PUT | `/api/pillars/{pillar_id}` | Operator. `{"mode": "off" \| "watch" \| "help"}` and/or `{"reads_messages": true \| false}`; answers with the same object. Applies from the next message with no restart (the seam is built or closed off the event loop; a turn already running finishes with the seam it started with). Saves only `pillars.shadow.enabled` / `.apply` / `.content` with the comment-preserving config edit (`help` writes `apply: [skill_surface]`, skills only; `watch` writes `apply: []` when leaving help); a change that cannot be saved is not applied (`409 not_saved`). Any other field, the command line included, is `400`; an unknown id `404`; turning on a pillar with no `command` configured `409 not_set_up` |
| GET | `/api/pieces` | Operator (a scoped device is `403 operator_only`). The fleet view of the pieces Prometheus connects out to (a voice box, a model server): `{"v": 1, "pieces": [...], "pending_limit": 16}`. Each entry has `id` (opaque), `name`, `kind` (`piece` or `agent`), `state` (`pending`, `approved`, `ignored`), `source` (`discovered`, `manual`, `config_file`), `verified` (false shows as "not verified"), `editable`, `fp` (the node key's 16-hex fingerprint, or null), `tls_spki_sha256`, `address`, `address_class` (`loopback`, `mesh`, `lan`, `public`), `offers` (`{kind, api, url}`), `uses`, `health` (`{state, since}`), `created_at`, `updated_at` and `last_seen`. Pending pieces, stored ones, and a read-only `config_file` row for each voice use `prometheus.yaml` names (that entry wins). The secret a piece uses is never in it. Contract: [docs/contracts/pieces.md](../contracts/pieces.md). |
| POST | `/api/pieces/probe` | Operator. `{"address": "<host>[:<port>]"}`: looks for a voice box at that one machine (the port, or the usual voice ports) and holds what it finds as `pending`, answering `{"found": [entry + "prompt"], "reason", "detail"}`; `reason` is `no_answer` or `not_a_piece` when nothing is found. Plain HTTP only to this machine or a mesh VPN address: a LAN or public address is `422 plaintext_not_allowed`, and HTTPS is `422 tls_not_supported` for now. Nothing but empty requests is sent. At most 16 pieces wait at once (`429 pending_full`); each waits 10 minutes. |
| POST | `/api/pieces/{id}/approve` | Operator. `{"uses"?: ["stt", "tts"]}` (default: all it offers). Stores it, and voice uses it from the next request, with no restart and no file edit. A piece that asks for a key (`needs_key`) is approved with it: `{"secret": "<key>"}`, once, on this route only. It is written to the env file and sent only to that piece, only on this machine or a mesh VPN address (anything else is `422 secret_needs_proof`). Without it the answer is `422 key_required`. The key is never repeated in any answer or log, and forgetting or ignoring the piece removes it. |
| POST | `/api/pieces/{id}/deny` | Operator. Drops a pending piece. |
| POST | `/api/pieces/{id}/ignore` | Operator. Keeps it, unused, so a probe of it answers `ignored`. |
| DELETE | `/api/pieces/{id}` | Operator. Forgets a piece; voice stops using it at once. A `config_file` row is `409 config_file_entry`. Contract: [docs/contracts/pieces.md](../contracts/pieces.md). |

The owner hears about a request in Beacon (the `pairing_pending` frame below), in the terminal (`oara pair list | approve <id> | deny <id>`, which uses these routes with the global token), and in Telegram only if `pairing.telegram_prompts` is on (off by default; plain text with Approve and Deny buttons, private chats only). The first decision wins on every channel; the others are told.

The token is **sealed** to the key the device sent (X25519, HKDF-SHA256 with the request id as salt, ChaCha20-Poly1305 with the request id as associated data), so it is never in clear on the wire or at rest; `tests/vectors/pairing_seal_v1.json` holds bytes to check a client against. A retried poll returns the same sealed blob until the device acknowledges or five minutes pass, and a device nobody collects within five minutes of approval is revoked. An approved device is an ordinary, **scoped** one: it owns no conversations and sees none of the operator's.

### Owner codes: your own device, on this computer or another

An approved device is scoped, and the API token cannot approve a worker's request (a model can read it), so a Beacon on another computer (a MacBook reaching a Mac mini over Tailscale) needs an **owner device** of its own. Run `oara pair --owner` on the machine Prometheus runs on: it prints a one-time code, `1234-5678`, and waits. Type it into the Beacon you want as your own, on this computer or another; that Beacon gets an owner device token, and the terminal says who used the code, whether it was on this Mac or another computer, and from which address (or that it expired or was replaced), and warns as soon as anyone types a wrong code. Ctrl-C cancels it. It shows the code only on a terminal (over ssh, `ssh -t`): piped, or run by the agent's own shell, it asks for no code at all. Contract: `docs/contracts/device-scoping.md` 6.5.

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/pair/owner-codes` | The **global token, from this host**: a loopback peer, or the daemon's own address when it is bound to one address, and never a request with a relay header (`X-Forwarded-For`, `Forwarded`, `X-Real-IP`, `Via`, `CF-Connecting-IP`, ...). Returns `{code_id, code, expires_at, ttl_seconds}`: 8 digits, good for 5 minutes, for one redemption. Only one code is live; a new one replaces it. 403 `not_this_machine` from anywhere else, 403 `global_token_only` for a device (an owner device is not root), the gate's 403 `operator_only` for a scoped device, 400 `browser_not_allowed` for a request with `Origin`, 403 `pairing_unavailable` with no API token set. |
| GET | `/api/pair/owner-codes/{id}` | Same gate. `{code_id, status, expires_at, redeemed_by, wrong_attempts}`: `status` is `pending`, `redeemed`, `expired`, `replaced` or `canceled` (wrong guesses never end a code); `wrong_attempts` is how many wrong codes were tried at it; once redeemed, `redeemed_by` is the new device, `{id, name, platform, source}`, `source` being the address it came from. 404 `unknown_code`. Never carries the code. |
| DELETE | `/api/pair/owner-codes/{id}` | Same gate. Cancels a pending code (200 with its status); 409 `not_pending` for one that already finished; 404 `unknown_code`. |
| POST | `/api/pair/owner` | **Public.** `{code, device_name, platform}`; the code may be typed with a space or hyphen in the middle. `code` must be a string and `device_name` 1 to 64 characters with no control or format characters (otherwise 400 `invalid_request` naming the `fields`, which spends no try); `application/json`, at most 4 KiB, no `Origin`. Returns `{token, device_id, name, owner: true, endpoints, tls}`: an owner device token of its own (`owner_source: "owner-code"` in `GET /api/devices`), and `endpoints` / `tls` built as for an approved pairing poll. Wrong, expired, used, replaced, cancelled, a shut-out address, a minute already full of wrong guesses, or no code at all are one answer, 401 `invalid_code`. **No wrong guess burns the code** (a stranger could otherwise switch the owner's code off): five wrong tries shut an address out (an IPv6 /64 counts as one address), and at most ten wrong tries a minute are compared at all, from everyone together; past that every try is refused unread, the right one included, until the minute passes. So a guesser gets about 50 chances in 10^8 per code, and can delay a redemption but not cancel it. The answer also carries `instance_id` and `node_pub` (equal to `/api/status`'s), to pin for the identity challenge. |

The code lives only in the daemon's memory, as a digest; a restart ends it. Nothing logs the code or the token; each issue, wrong try, shut-out address, full minute of guessing, redemption (with the name and source address), expiry, replacement and cancel leaves one `pairing: owner-code` line. Each issue and redemption is also sent to the operator's sockets as an `owner_code` frame (below), so it shows on every Beacon the owner has open. The host test keeps a remote Beacon that holds the API token from simply asking for a code; it is not a wall against a determined holder of that token, which can already run code on the machine (an MCP server, the agent's shell) and call the route from there. Keep the API token off other computers: a Beacon that redeemed a code should drop it. The token is in the answer in clear, as for same-Mac pairing, so redeem over TLS, a tailnet or loopback. A redeemed device is listed and revoked like any other, and nothing else revokes it: not this Mac's re-pairing, and not a second redemption (each computer keeps its own).

### Chat

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/chat/send` | Send a chat message. Body: `{"session_id": "my-session", "message": "..."}` (the field is `message`, not `content`); optional `mode` (`"agent"`/`"chat"`), `tool_choice`, and `references` (@-references, see below). Returns `{"run_id", "status": "sent"}`; the reply streams over the WebSocket and lands in `GET /api/sessions/{session_id}/messages`. **`client_msg_id`** (optional, a string you choose) names the message: a repeat of it in the same session is the same message, so a retry after a dropped reply does not post twice. The repeat is answered `200 {"run_id": <the first one's>, "status": "sent", "duplicate": true}` and nothing is dispatched. A different id, or none, is a different message, even with identical text; the same id in another session is another message. A refused request (`400`, an unknown session) and a send whose dispatch failed claim nothing, so they can be retried. The daemon remembers the ids it accepted in memory (the last 4096) and reads older ones, and ones from before a restart, from the stored rows |
| POST | `/api/chat/interrupt` | Stop the running agent turn in a session — the chat Stop button. `{"session_id": ...}`; idempotent (`stopped: false` when nothing is running). Completed rounds persist, a mid-generation partial is kept as an assistant turn, and every client sees the broadcast `chat_done{interrupted:true}`. **Stop means stop**: messages that were waiting behind the turn do not start by themselves; they stay in the chat, not answered, and are *held* (see [Waiting and held messages](#waiting-and-held-messages)). Returns `{session_id, stopped, held}`, `held` being how many messages the session now holds. HTTP twin of the WS `interrupt` frame |
| POST | `/api/chat/send-on` | The one tap after a Stop: send on every message the session holds. `{"session_id": ...}` → `{session_id, sent}`. Each runs as the turn it would have been, in order, with what it was sent with (a scoped device's message stays a scoped device's), and is not added to the chat again. A turn running now is not disturbed: they wait behind it. `sent: 0` when nothing is held, for a session that is not the caller's, and while paused (they stay held). `400` without `session_id`, `503` without the bridge |
| POST | `/api/chat` | Send a chat message and wait for the reply. Body: `{"session_id": "my-session", "content": "..."}` (the field is `content`, not `message`). `content` may also be a list of `text` and picture parts (`image_url`, `input_image` or `image`), but no picture is read on this route: the model gets a note that it did not see one, and the reply carries `notices`, a list of sentences to show the person. Any other shape is `400`. The turn runs in session `web:<session_id>`, starts from the same system prompt as `/api/chat/send` (memory files included), and returns `{"text", "turns", "usage", "served_by"}` when it ends. `served_by` names the model that answered (the fallback, when one took the turn) and is left out when no model answered. Optional `mcp_headers` (`{"<server>": {"Authorization": "Bearer ..."}}`) gives a named HTTP MCP server extra headers for this turn's calls only; see [Per-turn MCP headers](#per-turn-mcp-headers). `503` when the daemon hasn't wired the WebSocket bridge |

### Waiting and held messages

A message sent while a turn runs in its session **waits** for its own turn: its `chat_message` echo carries `waiting: true`, and every client gets a `turn_waiting` frame with the count, so a chat can show "1 message waiting". Without a Stop it runs when the turn ahead of it ends, as before.

**Stop holds what was waiting.** After `interrupt`, a waiting message does not start by itself. It stays in the chat, not answered, and its row id is listed in `held`; `POST /api/chat/send-on` (or the WS `send_on` command) sends every held message on. Stopping one chat holds only that chat's messages.

| Where | Shape |
|---|---|
| `turn_waiting` frame | `{session_id, running, waiting, held: [row_id, ...]}`. Sent when a message starts waiting, when a waiting message's turn starts, when Stop holds (and again, `running: false`, once the stopped turn has ended), and on send-on |
| `GET /api/sessions/{session_id}/waiting` | The same payload, for a client that (re)opens a chat. A session path of someone else's session is a `404`, like `/messages` |
| `chat_message` (user echo) | `waiting: true` when the message waits behind a running turn; absent otherwise |

Held is kept in memory: after a daemon restart a held message is an ordinary unanswered row, and `held` is empty. The `subscribed` ack lists `turn_waiting` in `server_capabilities` on a daemon that does all of this.

**What a local model reads.** On a local route (llama.cpp, Ollama, LM Studio, vLLM, TensorFold, or an OpenAI-compatible server at a home address), a waiting message is not shown to the turn running ahead of it, and its own turn reads it after the rows that landed below it, so the conversation the model reads ends on the question it answers. After a turn the person stopped, the person's next message reaches the model with one line on top, `[The person stopped this task here.]` (right after the last row that turn left, and only when that next message is the owner's own); nothing else is added. Nothing stored changes: the stored order, the ordinals and the history are as they were. A cloud route is sent exactly what it was sent before.

**Drift.** On a local route, when the divergence check says "diverged" three times in a row, the chat gets one `chat_message` with `role: "system"`, `notice: "drift"`, `content: "This may have gone off track. Stop it, or let it carry on."`, `turn_message_id` (the running turn's reply) and `consecutive`. Once per turn, never stored, never read by the model, and it stops nothing: Stop is the person's. A cloud route gets no drift line.

### Chat projects

A chat project is a named folder on this Prometheus's computer with standing instructions (`PROMETHEUS.md`) and reference files; a conversation filed in it works in that folder. Projects belong to one instance. The `subscribed` ack lists `projects` in `server_capabilities`; `404` from `GET /api/chat-projects` means this daemon has none. Design: [docs/design/chat-projects.md](../design/chat-projects.md). Errors are `{"error", "kind"}`.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/chat-projects` | The owner: `{"role": "owner", "rev", "projects": [...]}`. A chat-only device: `{"role": "chat_only", "projects": [{"id", "name", "sessions"}]}`, only projects its own conversations are in |
| POST | `/api/chat-projects` | Owner. `{"name", "folder"?, "import_key"?}`: `201` created, or `200` with `created: false` (same import key, or same name with no different folder). No `folder` makes one under `projects.root`. `400 bad_folder`, `409 name_taken` / `folder_in_use` |
| GET, PUT, DELETE | `/api/chat-projects/{id}` | Owner (a chat-only device may GET a project its conversations are in). Rename with `{"name"}`; delete unfiles and deletes no file |
| PUT | `/api/sessions/{session_id}/project` | Owner. `{"chat_project_id": "<id>" \| null, "keep_workspace"?, "replace_workspace"?, "device_session"?}`. Binds the conversation to the folder unless `keep_workspace` (a label only). `409 workspace_set`, `409 device_session`, `400 machine_session`, `404 unknown_session` / `unknown_project` |
| GET | `/api/chat-project-suggestions` | Owner. `{"suggestions": {"<session_id>": {"key", "label", "share", "calls", "project"}}, "rev"}` for recent unfiled conversations |
| GET, PUT | `/api/chat-projects/{id}/instructions` | Owner. GET: `{"content", "rev", "max_chars", "effective"}` (`effective`: what the loader reads, with `truncated`, `omitted`, `shadowed_by`, `symlink`). PUT `{"content", "base_rev", "shadow_ok"?}` → `{"ok", "rev"}`. `409 conflict` (with the current `content` and `rev`), `409 would_shadow` (with `files`), `409 not_a_file`, `409 folder_missing`, `409 too_large` (file over 1 MB), `400 too_long`. Bytes that are not UTF-8 read as U+FFFD, so saving back what was read rewrites them |
| GET | `/api/chat-projects/{id}/files` | Owner. `{"files": [{"name", "size", "mtime", "mime"}]}` |
| PUT | `/api/chat-projects/{id}/files/{name}` | Owner. **The raw file bytes as the body** (not base64, not multipart), up to 20 MB; `?replace=true` overwrites. `409 exists`, `409 too_many` (200), `413 too_large`, `400 bad_name`. Names are normalised to NFC |
| GET, DELETE | `/api/chat-projects/{id}/files/{name}` | Owner. The bytes (`attachment`, `no-store`; markup is served as `application/octet-stream`) / `{"ok": true}`. `404 unknown_file`, `400 bad_name` |

`GET /api/sessions` rows carry `chat_project_id`; `POST /api/sessions` accepts it (owner only). Owner sockets get `chat_project_changed` (`rev`, `project_id`, `change`, `session_id`) on every change made through these routes; an edit the agent makes with its file tools sends none.

### Speech — a reply read aloud

Through the voice box Prometheus already uses (`stt.url` / `tts.url`, or one approved by its address). The owner and chat-only devices may call all four, with chat's limits; a device hears only its own sessions. The `subscribed` ack lists `speech` in `server_capabilities` when a voice box is set up. Design: [docs/design/speech-route.md](../design/speech-route.md).

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/speech` | What works now: `{"version": 1, "stt": {"configured", "state", "reason"?}, "tts": {...}, "audio": {"mime": "audio/wav"}, "limits": {...}}`. `state` is `ok`, `down` or `unknown`. Never the box's address or key |
| POST | `/api/speech/transcribe` | Audio in (the body, with an audio `Content-Type` from `gateway.media`), `{"text"}` out; optional `language`. The app sends the text with `/api/chat/send`. `415`, `413` (`too_large`, or the daemon-wide `request body too large` when `Content-Length` says over 2 MB: match on the status), `400 bad_audio`, `503 speech_unavailable` |
| GET | `/api/sessions/{session_id}/speech` | The session's reply as an NDJSON stream (`application/x-ndjson`): `start`, `reply`, `phrase` (with base64 WAV), `discard`, `keepalive`, then one `done` with its `reason`. Optional `message_id` (a reply that is running or ended in the last 120 s) and `wait` (seconds to wait for the next turn, 1 to 120, default 30). Open it before sending, or pass the `message_id` from the first `chat_delta` |
| POST | `/api/speech/speak` | `{"text"}` (up to 20,000 characters) as the same stream |

When the voice box is down the answer is `503 {"error": "speech_unavailable", "voice", "message"}`, or a final `done` with `reason: "unavailable"`, `voice`, `message` and `resume_at` (where the unspoken text starts): the app reads the rest with its own voice and says so. At most two streams or transcriptions at once per caller and four from devices other than the owner's (`429 speech_busy`); with auth off every caller is the same caller. A bad query value is `400 {"error": "bad_query", "detail"}`; an unknown query parameter is the daemon-wide `400 {"error": "unknown query parameter: …", "unknown", "accepted"}`.

### Git status of a work folder

`GET /api/sessions/{id}/git` is advertised by `git/1` in `server_capabilities` of the `subscribed` ack, and only where Prometheus can prove git is held: git runs under a process limit of zero (`RLIMIT_NPROC`), set by a small `sh` that then becomes git, so a program named in a repository's own configuration (`core.fsmonitor`, a `filter.*.clean`, a submodule's settings) cannot be started by it. A self-test at startup starts a child under the limit; where one still starts (root, a container that does not count processes per user) the route answers `unreadable` / `unsafe_here` and `git/1` is not advertised. The reading is also fixed: git is found by absolute path (never the daemon's `PATH`), its arguments and environment are fixed lists, a work folder's repository must be plainly there (`<top>/.git`, a linked worktree that names the folder back, or a submodule) with a top the daemon would accept as a workspace, a repository that borrows another's history (a `commondir` file, an alternates list, links in place of its index, refs or objects) is refused as `not_read`, and each command has 4 seconds and 4 MB. Nothing writes, fetches or pushes, and nothing here is a tool the agent can call. The pull request comes from `gh`, run at `/` with `--repo owner/name` parsed from the remote, so it never reads the folder's own git settings; answers are kept 60 seconds, and at most six questions go to GitHub a minute. Frames are sent for sessions an owner device watches: one it names in its subscribe filter, or any recently active one when it has no filter. The 30-second timer reads at most 20 sessions a tick (rotating), and only while `git/1` is on. git older than 2.31 is not served.

### OpenAI-compatible surface — `/v1`

Any client that speaks the OpenAI chat-completions wire (Open WebUI, LobeChat, Continue, Zed, the `openai` SDKs) can point at the daemon with the same bearer token. Beacon stays the surface; this is the second door.

| Method | Path | Description |
|---|---|---|
| GET | `/v1/models` | The keys from `/api/models` that have a credential present, in OpenAI's list shape (`id` = the catalog key: `local`, `claude`, `qwen:qwen3.7-max`, …) |
| POST | `/v1/chat/completions` | One agent turn. `messages` (system/user/assistant, string or text parts), optional `model` (a key from `/v1/models`, default `local`), optional `stream` (SSE chunks ending in `data: [DONE]`), optional Prometheus extensions `mode` (`agent` default, `chat` = no tools) and `mcp_headers` (as on `POST /api/chat`). `model` in the reply echoes the key you asked for; `prometheus.served_by` names the model that answered (on the final chunk when streamed) |

What to expect, stated plainly:

- **Stateless, like OpenAI.** Send the whole conversation each call; each call runs one turn in a fresh `openai:<id>` session that persists nothing to LCM or memory. The daemon's own sessions are untouched. The response carries `prometheus.session_id` so a telemetry row can be traced.
- **Tools run server-side and are never surfaced.** The model uses Prometheus's tools behind its security gate; the client sees only text. A request that sends `tools`, `functions` or `tool_choice` is refused with `400 tools_unsupported` rather than having them ignored. A non-read-only tool that needs approval blocks the turn exactly as it would for Beacon.
- **`system` messages are appended** to the daemon's own system prompt as client instructions; they never replace the identity, tool and safety text.
- **Ignored on purpose:** `temperature`, `top_p`, `max_tokens`, `n`, `stop`, `logprobs` — the loop owns generation settings. Image and audio content parts are refused (`400 unsupported_content`).
- **Errors** use OpenAI's envelope (`{"error": {"message", "type", "code"}}`): `404 model_not_found`, `400 last_message_not_user`, `502` with the classified turn error when the loop dies, `503` when no loop is wired.

```bash
curl -s -H "Authorization: Bearer $TOKEN" http://localhost:8005/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"What is the Context7 library ID for httpx?"}]}'
```

### Telemetry & events

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/telemetry` | Per-model-per-tool call stats |
| GET | `/api/usage` | Token usage and cost per model, `?days=N` (1–365) for a window. One row per model in `models[]`, with `billing` (`metered`, `subscription`, `local`, `unknown` or `mixed`), `billing_source`, `billing_reason` and `cost_usd` (`null`, never `0.0`, for anything not metered), plus `billing_breakdown`: one segment per billing mode, provider and plan the model's tokens went through. Each segment and each model row carries `provider`, the provider id the call went through as stamped when it was made (the `services[].id` of `/api/providers/keys`, or a registry name such as `llama_cpp` for a provider that has no key card), and `plan`, the plan in force at call time (a plan id from `/api/providers/keys` `plans[]`, `custom` or `workspace`). Both are `null` on calls recorded before the daemon stamped them, and `plan` is `null` for a provider without plans. A model row is summarised over its stamped segments (provider recorded): `mixed` when they differ, `null` when none is stamped; older unstamped segments keep `null`. Never a host or URL; a later plan change does not move history. Advertised by `usage_provider` in `server_capabilities` |
| GET | `/api/pairs` | Repair pairs / golden traces |
| GET | `/api/events/recent` | Recent event feed |
| GET | `/api/activity/recent` | Recent activity feed |

### Memory, wiki, LCM & sentinel

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/soul` | The persona every prompt carries (`SOUL.md` in the config directory): `{content, bytes, modified_at, rev}`. **Operator only**: the global token or an owner device; a scoped device is `403 operator_only`. No file is `404`; a `SOUL.md` that is a link is `409` and is not followed; one over 256 KB is `413`, unread |
| PUT | `/api/soul` | Edit or create `SOUL.md`. Body `{"content": "...", "base_rev": "<rev from GET>"}`; `base_rev: ""` creates one when there is none. A `base_rev` that is not the file's current `rev` is `409 conflict` with the current `rev`, and nothing is written. The previous version is kept beside it as `SOUL.md.bak-<UTC stamp>`; the daemon never deletes a backup. The file is replaced atomically; a `SOUL.md` that is a link is `409` and is not followed. At most 256 KiB (UTF-8, no NUL); unchanged content is `200` with `changed: false`. Answers `{ok, changed, created, rev, backup, bytes, takes_effect: "next_start"}`: the prompt is built when the daemon starts. Every save or refusal writes a security-audit row (`soul.update`, never the text). **Operator only**, like the GET. The agent's own tools and shell still cannot write SOUL.md. A daemon that has it lists `soul_write` in the WebSocket `subscribed` ack's `server_capabilities`. |
| GET | `/api/memory/current` | Current MEMORY.md / USER.md contents with char budgets |
| PUT | `/api/memory/current` | Replace MEMORY.md / USER.md content (Beacon's Memory editor). Body `{"memory": ..., "user": ...}` — null/absent leaves a file untouched. The previous content is **snapshotted to `~/.prometheus/memory-history/` before every write**; over-budget content is a 400 with nothing written. Optional `base_memory`/`base_user` enable optimistic concurrency: if the file changed since the client loaded it, the write is refused with **409 + the current truth**, so the editor can rebase its draft |
| GET | `/api/wiki/stats` | Wiki page/link stats |
| GET | `/api/lcm/{session_id}` | Durable conversation store view for a session |
| GET | `/api/sentinel` | Sentinel subsystem status |

### Skills & profiles

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/skills` | Skills overview |
| GET | `/api/skills/list` | Full skill listing |
| GET | `/api/skills/{name}` | Single skill detail |
| POST | `/api/skills/{name}/pin` | Pin a skill |
| DELETE | `/api/skills/{name}/pin` | Unpin a skill |
| GET | `/api/profiles` | List agent profiles |
| PUT | `/api/profiles/active` | Switch active profile |
| PUT | `/api/devices/{device_id}/profile` | Hold a device to a profile, or ask to lift its hold. Body `{"profile": "<name>"}`; null or blank lifts it. Operator only. Setting a hold on a device with none applies at once; lifting or changing one answers **202** with a pending request (`pending.request_id`) and the hold stands until a person approves it: the Telegram owner with `/approve`, or a Beacon device a person marked. The API token, an owner device's token and the held device itself cannot approve it, and `/approve all` skips it. Every run under one of that device's sessions is offered only the profile's tools and refused any other at the call, with no fallback that widens it (a held profile that matches no tool, or no longer exists, runs none). The device cannot lift or change its hold, its sessions' profile or the active one, and while the hold stands its sessions cannot be rebound (`PUT /api/sessions/{id}/profile` answers 409). An owner device cannot be held (400). `GET /api/devices` shows each device's `profile` |
| POST | `/api/devices/{device_id}/activity` | Register a Live Activity's update token. Body `{"kind": "turn" \| "task" \| "coding" \| "desktop", "id": "<job id>", "activity_token": "<token>"}`; `{"session_id", "activity_token"}` still means `kind: "turn"`, with the session id as the id. A device registers only for itself (the API token, for any). A turn must be in a session the device owns (otherwise 404 `unknown session`); the other kinds are the operator's (a scoped device gets 403 `operator_only`). A turn's tokens are stored apart from the other kinds', so session `coding:c1` and coding run `c1` never share one. Updates go out at most every 10 s and the last push is an `end` whose `phase` says how the job ended (`done`, `failed`, `stopped`, `paused`); the token is dropped then. A token for a job that ended in the last 10 minutes is answered `{"ok": true, "ended": true}`: the end is sent to it at once and it is not stored |
| DELETE | `/api/devices/{device_id}/activity` | Drop one activity token. Body `{"kind", "id"}` or `{"session_id"}` |
| PUT | `/api/devices/{device_id}/activity-start` | Register the device's push-to-start token (iOS 17.2), body `{"token": "<token>"}`, so the daemon can start a Live Activity on it for a job it did not start: once a turn, task, coding run or desktop task has run 60 s and is still running, every owner device gets one `event: start` (`attributes-type: "JobActivityAttributes"`); a scoped device only for a turn in a session it owns. Every start and update carries `stale-date` (now + 45 s), so an activity whose daemon died shows as stale. The keys are in [docs/reference/job-activity.json](../reference/job-activity.json). A device registers only for itself (the API token, for any); never listed by `GET /api/devices` |
| DELETE | `/api/devices/{device_id}/activity-start` | Drop the device's push-to-start token |

A held device suits a caller beside the owner's own assistant that must never run shell, file or web tools: give it an ordinary (scoped) device token, hold it to a profile listing only the tools it may use, and the owner's other devices and gateways keep the instance's default profile. A held device never reaches the desktop either: computer use refuses to start or bind a task for one of its sessions, whoever asks, it is never a person for computer use, and it cannot be marked for it (409).

### Tools — deferred loading

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/tools/deferred` | Deferred-loading state: the configured tri-state, the **effective** resolution and its source (e.g. `auto → enabled (local provider)`), and advertised/total schema counts |
| PUT | `/api/tools/deferred` | Set the tri-state override. Body `{"enabled": true\|false\|"auto"}` — `"auto"` *is* the cleared state. Applies at the **next run start** (the advertised set is frozen per run); persisted to the on-disk yaml with a surgical single-key write |

### Learning — skill recording & drafts

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/learning/live-upload` | Ingest a live DOM recording (multipart: `events` + `metadata` JSON + screenshots; 32 MB body cap). Answers `status: "draft"` with a `draft_id`: the recording waits as a skill draft until the owner accepts it. Callable by the owner token or an upload-only device (`POST /api/devices` with `upload_only` and `extension_id`). 503 when `learning.live_recorder.enabled: false` |
| POST | `/api/learning/video-ingest` | Start background video/YouTube ingestion toward a skill **draft** (never auto-persisted). 503 when `learning.video_ingest.enabled: false` — which is the shipped default |
| GET | `/api/learning/skill-drafts` | List pending skill drafts |
| GET | `/api/learning/skill-drafts/{draft_id}` | Draft content + provenance sidecar |
| POST | `/api/learning/skill-drafts/{draft_id}/accept` | Persist a reviewed draft to `skills/auto/` (optionally with edited `content`); the validated write path every machine-written skill uses. Owner only: this is the approval step for a recording. **409** with `conflict: {skill_name, files, served_elsewhere}` when a skill with the name is already served — auto files, or a builtin or user skill (the draft stays); `replace: true` archives the auto files to `skills/auto/archive/` and writes the draft in their place (builtin and user skills are never modified; the draft is served instead), and the 200 lists the archived files under `replaced` |
| POST | `/api/learning/skill-drafts/{draft_id}/reject` | Archive a draft to `drafts/.rejected/` (never deleted) |

Draft lifecycle events (`skill_draft_created` / `skill_draft_accepted` / `skill_draft_rejected` / `video_ingest_failed`) ride the WebSocket's `sentinel_signal` fan-out. See the [Record a Skill guide](record-a-skill.md).

### Cron

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/cron` | List cron jobs |
| POST | `/api/cron` | Create a cron job |
| PUT | `/api/cron/{name}` | Update a cron job |
| DELETE | `/api/cron/{name}` | Delete a cron job |
| POST | `/api/cron/{name}/run` | Run a job immediately |

### Files & documents

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/files` | List workspace files |
| GET | `/api/files/read` | Read a workspace file |
| GET | `/api/documents` | List editable documents |
| GET | `/api/documents/content` | Read a document |
| PUT | `/api/documents/content` | Save a document |
| POST | `/api/documents/edit` | Apply a span-bounded edit |
| POST | `/api/documents/suggest` | AI redlines — one-shot model call returning JSON suggestions (not an agent loop) |

### Artifacts — the agent's outbox

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/artifacts` | List the outbox manifest — files the agent saved into `~/.prometheus/files` for delivery |
| GET | `/api/artifacts/{id}` | Download an artifact as an attachment (`Cache-Control: no-store`) |

Artifacts are **content-addressed**: ids are a sha256 prefix of the file bytes, so clients never send a path and the whole path-traversal class stays out of the wire contract. Ids survive renames, identical bytes dedup, and symlinks/dotfiles/files over 1 GiB are never indexed.

### Paperclip gateway

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/paperclip/wake` | Wake webhook for a [Paperclip](https://github.com/paperclipai/paperclip) fleet manager — runs one awaited agent turn against a checked-out issue. Returns **503 when `gateway.paperclip.enabled` is false**, which is the shipped default; the feature is off unless you configure it |

### Approvals

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/approvals` | Poll pending approval requests. Each carries `critical`: `true` means answer it in the app, never from a notification (its push has no Approve). Rules: `permissions/critical.py`, owner lists `push.critical_*`. A nudge about where to answer, not a security guard: every request already needs a person, and a request judged ordinary is still read and approved by one. `arguments` is the redacted view the person reads (a leading `⚠` entry when anything was masked, cut or left out; an `…` entry when more arguments than fit). `arguments_cut: true` is present only when something the person would want to see was NOT sent: an argument named `_x` (with a plain-handle value) left out, a name or a value cut (even when masking left nothing of the cut to see), an overflow, or a worker's arguments not all sent. It is absent otherwise, never `false`. A value that was only masked (`***`) is not a cut, nor is a desktop action's own handle (`session`, `snapshot_id`, `element_token`) left out of its prompt (any other tool is shown an argument of those names like any other), nor an empty value (shown). The `approval_pending` frame and `GET /api/approvals/{id}` carry the same fields. The push never carries `arguments` or `arguments_cut` |
| GET | `/api/approvals/{request_id}` | One request: `200` with the list's entry while pending, `410` with `resolution` and `detail` once it has ended, `404` when it is not yours or was never raised here |
| POST | `/api/approvals/{request_id}/approve` | Approve one request. The path takes one request id (the 8-character id the queues mint) and nothing else: `all`, a scope word or any other value is a `404` that answers nothing. Approving everything at once is a chat command (`/approve all`), not offered over REST |
| POST | `/api/approvals/{request_id}/deny` | Deny one request, by the same one-id rule |

**A request that has ended cannot be answered.** Approving or denying a request that is no longer pending acts on nothing and is **410** `{"ok": false, "error": "no_longer_active", "resolution", "detail", ...}` (the approve route's usual `remembered`, `grant_id`, `message` and `skipped` keys are there too). `resolution` says how it ended: `withdrawn` (with the reason in `detail`), `approved`, `denied`, `expired`, or `null` when this daemon has no record of it (the queue is in memory, so a restart ends every request). A scoped device still gets 404 for a request that is not its own conversation's. `all` is not a request id.

**A request is withdrawn when whatever asked can no longer act on an answer.** The moment a spawned worker's process ends (it finished, its time limit ran out, it was stopped or killed, or a context-overflow retry replaced it) its requests leave the queue, and when the daemon shuts down or restarts everything still pending does. Each sends `approval_resolved` with `resolution: "withdrawn"` and a `reason` ("its time limit ran out", "it was stopped", "the daemon is shutting down"), so every connected client drops the card, plus a Telegram notice to the chat that was asked. Whatever was still waiting on it gets a denial.

### Benchmarks

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/benchmarks/run` | Run the eval suite |

### Models & per-session overrides

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/backends` | Every local inference backend the daemon knows (the primary as `local` + `backends:` in config) and what each is serving — model, reported window, detected vision, latency, `stale`, `changed_at`. Probes through the registry's TTL; `?refresh=1` forces every backend |
| POST | `/api/backends/{name}/probe` | Force one backend's probe now; 404 for an unknown name |
| GET | `/api/models` | Model catalog (local + backends + cloud providers). Backend rows carry `backend`, `health` (the registry's last probe: `ok`, `probed`, `stale`, `n_ctx`, `latency_ms`, `error`, `changed_at`), `available` = reachable, `vision` = detected. The `local` row carries the same two fields. `vision` on the `local` row is the boot provider's **detected** capability (llama.cpp `/props` modalities, i.e. an mmproj is loaded) — the same value the image-upload gate uses; on cloud rows it is the preset's declared flag. The response also carries `catalog_note` — the catalog is a list of **defaults, not limits**: the model string in `prometheus.yaml` is free-form (only the *provider* name is validated), so a client should not render this as a closed menu |
| POST | `/api/models/{preset}/choices` | **Owner only.** Adds a model name to a cloud preset's picker list, so a session can pick it with `POST /api/sessions/{id}/model`: the list stays the boundary, and only the owner lengthens it. Body `{"model": "<name>"}` (`PUT /api/model`'s rule: letters, digits and `. _ : / @ + -`). Saved to `slash_commands.<preset>.models` in `prometheus.yaml` (comments kept) and to the running config, so it is choosable at once and after a restart. The first add also writes the names the picker already offers (minus the default), because a user list replaces the built-in one. A name already offered is a 200 that writes nothing. Answers `{"key": "<preset>:<model>", "models": <GET /api/models' models>}`. Refusals are `{error, message}`: `unknown_preset` 404, `bad_model` 400, `backend_preset` 409 (a local backend's list is the models it serves), `no_config_file` 409, `persist_failed` 500, `operator_only` 403 |
| DELETE | `/api/models/{preset}/choices/{model}` | **Owner only.** Takes a name the owner added off the list (same answer). `is_default` 409 for the preset's default; `not_listed` 404 for a name that was not added, built-in names included; `model` may contain `/` |
| GET | `/api/sessions/{session_id}/model` | Current per-session model override |
| POST | `/api/sessions/{session_id}/model` | Set a per-session override (`local` clears back to the primary). A backend key (`4090`, `mini:qwen2.5:7b-instruct`) is **probed first**: 200 with the row on success, 503 with the probe's error and `health` when the box is down — nothing switches |
| DELETE | `/api/sessions/{session_id}/model` | Clear the override |
| GET / PUT | `/api/workers/model` | The **one operator setting for spawned workers** (`task_create type=local_agent`, subagents). By default a worker *inherits the spawning turn's route* — the picker key its session chose (`qwen`, `qwen:qwen3.8-flash`, `4090`) or `local` for the configured primary — so a conversation on a cloud model doesn't silently hand its worker to a local box with a smaller window. Only the picker **key** crosses into the child; the child re-resolves it through the same catalog the model picker uses, so endpoint and credential come from the route, never the command line. `PUT {"model": "<key or null>"}` overrides that for every worker: `null`/empty is **Same as chat** (the default, inherit), or a key from `GET /api/models` pins one route. The value is validated against the catalog when set (a typo can't become the setting) but its credential is checked at *spawn*, where a missing key is refused with the reason. The choice is stored in `<config dir>/worker_settings.json`, which wins over the `workers.model` yaml key — the daemon never rewrites `prometheus.yaml`. **An agent can never choose a worker's model**: a `model` argument on the spawn tools is refused unless it names the route this setting already chose, and a route that can't be served is refused with its reason, never substituted. |

### Provider keys & xAI OAuth

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/providers/keys` | List key-able services. Returns `set: true/false` per env var only — **never key values** — and, per chat provider, its subscription plans and the plan in use (an id, never a workspace host) |
| PUT | `/api/providers/keys/{service_id}` | Set a provider API key (persisted to `~/.config/prometheus/env`), optionally with a plan from the list (`"plan"`), saved together; takes effect without a restart. See [subscription plans](../reference/subscription-plans.md) |
| GET | `/api/providers/xai/oauth` | xAI SuperGrok OAuth status |
| POST | `/api/providers/xai/oauth/login` | Start the device-code OAuth flow |
| DELETE | `/api/providers/xai/oauth` | Remove stored xAI OAuth credentials |

### Coding runs

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/code` | Launch a sandboxed coding run |
| GET | `/api/code/{task_id}` | Run status / round telemetry |
| POST | `/api/code/{task_id}/stop` | Stop a run |
| POST | `/api/code/{task_id}/pause` | Pause between rounds |
| POST | `/api/code/{task_id}/resume` | Resume a paused run |
| POST | `/api/code/{task_id}/inject` | Inject mid-run supervision guidance |
| GET | `/api/code/{task_id}/diff` | Diff produced by the run |

### Project files

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/project-file` | Read a project file (daemon-routed; used by Loop Manager) |
| PUT | `/api/project-file` | Write a project file |

### Kanban — projects & stories

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/projects` | List projects |
| POST | `/api/projects` | Create a project |
| PUT | `/api/projects/{project_id}` | Update a project |
| DELETE | `/api/projects/{project_id}` | Delete a project |
| GET | `/api/stories` | List stories |
| POST | `/api/stories` | Create a story |
| PUT | `/api/stories/{story_pk}` | Update a story |
| DELETE | `/api/stories/{story_pk}` | Delete a story |
| POST | `/api/stories/reorder` | Reorder stories within/between columns |
| POST | `/api/stories/{story_pk}/dispatch` | Dispatch a story to a coding run |
| POST | `/api/stories/{story_pk}/undispatch` | Detach a story from its coding run |

## Setup-mode API

When the daemon starts with **no config file**, it boots a minimal setup server (`src/prometheus/web/setup_server.py`) instead of the full API. Only these routes exist in this mode:

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/hello` | The same seven-field answer as the configured daemon; `pair` is `code` here, and `fp` is empty (setup mode creates no state) |
| GET | `/api/setup/status` | Setup progress / pairing window state |
| POST | `/api/setup/pair` | Exchange the 6-digit pairing code for an API token |
| GET | `/api/setup/detect` | Probe for local backends (llama.cpp, Ollama, LM Studio, vLLM); also lists the cloud presets (`cloud_providers`: name, key env var, default model, whether the daemon already holds the key — never the value) |
| POST | `/api/setup/check-key` | Does this cloud key work? `{"provider": "openrouter" \| "anthropic" \| "openai" \| "gemini" \| "xai", "api_key": "..."}` → `200 {"result": "ok" \| "bad_key" \| "no_credit" \| "unreachable", "status"?, "detail"?}`, asked before `configure`; master token required. It calls each provider's own fixed address (there is no `base_url`; sending one is a 400), follows no redirect, writes nothing, and the key appears only in the provider's auth header — never in the answer, the URL or a log line, and no provider text is relayed. Classification is by HTTP status: 401/403 `bad_key`, 402 `no_credit`, 2xx `ok`, anything else (no network, a timeout, a redirect, a rate limit, a 5xx) `unreachable`, never `ok`. **Gemini and xAI answer an invalid key with a 400, not a 401** (recorded from the live services with deliberately invalid keys); for a 400 from those two, and only a 400, a machine-readable code names the key (Google's `ErrorInfo.reason` `API_KEY_INVALID`, xAI's `code` `invalid-argument`), any other 400 stays `unreachable`, and the English message is never read. **OpenRouter** is checked with one free call and then a one-token request on the setup default model, because an account with no credit answers the first with 200 and only a request that spends shows it; a refused key never reaches the second. **Gemini** is checked with its free native model list (the key in `x-goog-api-key`, one model) and then one one-token chat through the default OpenAI-compatible address the daemon sends chats to, with the default model and the key as a Bearer, the way the daemon sends it: `ok` only when that chat answers, a 401/403 there is `bad_key`, and a 429 there (a good key the provider will not run a chat for right now: a rate limit or a quota) is `unreachable` with a sentence saying so, never `bad_key`; a refused list never reaches the chat. **Anthropic, OpenAI and xAI** use their free model-list call, so a valid key on an empty account still answers `ok` there. |
| POST | `/api/setup/configure` | Write the chosen configuration. Local: `provider` + `base_url` + `model`, re-probed before writing. Cloud: `provider` (a preset name, `openrouter` included) + `api_key` (+ `model`), no `base_url`; the key goes to the env file, and a cloud provider with no key anywhere is refused (`cloud_key_missing`). Every input is checked before anything is written: a provider setup does not offer is `unsupported_provider` (even where its address answers), a key or token with a line break or far too long is `invalid_key` / `invalid_token` (the env file is line-based), a value that is not text is `bad_request`, and a disk that cannot be written is a coded 500 `config_write_failed` |
| POST | `/api/setup/complete` | Finish setup and hand off to the full daemon |

The pairing flow: at startup the daemon prints a crypto-random 6-digit code once in a console banner, and a client (Beacon's first-run screen, or curl) POSTs it to `/api/setup/pair` as `{"code": "123456"}` to receive the bearer token. The code is one-time-use, expires after 15 minutes, and locks after 5 failed attempts (only a wrong code burns an attempt); comparison uses constant-time `hmac.compare_digest`. Once paired, the client uses the returned token for the remaining setup calls and for the full API after `complete`.

**Setup errors are coded.** Every refusal in setup mode is `{"error": <code>, "detail": <English>, "fields"?: [...]}` with one status per code, and nothing is ever a bare-text 500 (an unexpected failure is `internal_error`). A client writes its own plain-English message from the code, and uses `fields` to mark the right input boxes; `detail` is for logs. The full list, with statuses and which routes raise each, is [docs/contracts/setup-errors.md](../contracts/setup-errors.md).

**Same-Mac pairing (the macOS app).** `Prometheus.app` starts under launchd, where nobody sees the banner, so on the app install (`PROMETHEUS_INSTALL_KIND=app`) the daemon also writes a one-time secret to `~/Library/Application Support/Prometheus/pairing/pair.secret` (a `0700` directory and a `0600` file: only this user can read it). An app on the same Mac, Beacon, reads it and sends it as the `code` in the same `POST /api/setup/pair`; the response is the same. The secret is accepted only from a loopback peer with a loopback `Host` header, a request that carries an `Origin` header (a web page) is refused with 400, it never expires but is used exactly once, and a wrong secret neither burns the six-digit code's attempts nor is blocked by its lockout. After setup, `POST /api/pair/local` accepts a fresh secret written by `Prometheus --pair`, so reinstalling Beacon does not strand a person: it is the one route that answers without a bearer, listed exactly in `web/public_routes.py`, and it answers 404 on any install that is not the app. Its `api_base_port` and `ws_port` are the ports the daemon is listening on, read from its own sockets, not what the config file names (which may have been edited since the daemon started, or ask for `0`). **What the credential is.** In **setup mode** (the daemon's first boot) `POST /api/setup/pair` returns the daemon's API token, because setup mutations authenticate with it and setup mode creates no `devices.db`; the client then trades it, once the daemon is configured, for a token of its own with `POST /api/devices` and `{"owner": true, "name": "..."}` (a global-token route, and only from this Mac's loopback address: another computer is enrolled as an ordinary, scoped device, or made an owner device with an owner code, above) and keeps only that. On a **running** daemon `POST /api/pair/local` returns an **owner device token** minted for that device alone — never the daemon's API token — in the same `{token, api_base_port, ws_port}` shape plus `revoked_previous`, an integer. An owner device is listed in `GET /api/devices` (`owner: true`, `owner_source`), is revocable on its own, and is operator-equivalent for sessions (it sees all of them, including ones that predate device scoping) and for managing devices; it is not root (it cannot enrol devices or define MCP servers: those stay the global token's). Pairing again from this Mac **revokes the earlier owner credentials of this Mac** in the same transaction, so a reinstall leaves no standing credential nobody holds; another computer's owner device (from an owner code) is never touched. **What this does not fix:** the global token is still valid and still sits in `~/.config/prometheus/env`, where the bash tool can read it, and on macOS the daemon has neither shell floor. This stops a paired *device* holding the master key; it does not stop a *model* reading it.

## WebSocket bridge (:8010)

The bridge (`ws_server.py`) forwards live chat streaming and SignalBus subsystem events to all authenticated clients.

**First-frame auth.** The very first frame after connecting must be an auth message, sent within 5 seconds (`AUTH_FRAME_TIMEOUT_SECONDS`), or the server closes the socket with code **4401** (the WebSocket mirror of HTTP 401). No data frames are sent before a successful auth.

```json
{"type": "auth", "token": "<PROMETHEUS_API_TOKEN>"}
```

On success the server replies with a `connected` frame.

### Client → server messages

| Type | Purpose |
|---|---|
| `auth` | First-frame token auth (required) |
| `subscribe` | Subscribe to event fan-out (server acks with `subscribed`) |
| `send_message` | Send a chat turn; accepts optional `tool_choice` (validated against the live tool registry), a `client_msg_id` for echo correlation (at most 128 characters after trimming; a longer one is refused with `bad_request`; over REST, `idempotency_key` is held to the same 128 and `session_id` to 256, and each of them must be a string), and `references` (@-references, resolved server-side before the turn is queued; an unresolvable one is an `error` frame with `kind`) |
| `chat_upload` | Upload an attachment (base64); a model that sees gets an image itself, any other model gets the main model's description of it, and documents get text extraction. An image nobody could read is said so: the model gets a note that it did not see it and must not guess, and a `system` chat message tells the person, after their message and before the reply. A model known not to take pictures is not tried. Audio (`audio/*`) is transcribed by the configured speech-to-text and the transcript is the user's message. Audio passes the same checks as Telegram's voice memos under `gateway.media`: the declared type must be in `allowed_audio_types`, the size within `max_file_size_mb`, and the bytes' signature must agree with the declared type. A refusal is a `system` chat message and no turn. Offer voice only when the `subscribed` ack lists `voice_input` |
| `switch_session` | Point this socket at a different session |
| `interrupt` | Stop the running turn: `{"type": "interrupt", "payload": {"session_id": ...}}`. The requesting socket gets an `interrupt_ack`; every client learns the outcome from the broadcast `chat_done{interrupted:true}`. Messages waiting behind the turn are held, not started ([Waiting and held messages](#waiting-and-held-messages)) |
| `send_on` | Send on the session's held messages: `{"type": "send_on", "payload": {"session_id": ...}}`. The requesting socket gets `send_on_ack {session_id, sent}` |

Example `send_message`:

```json
{
  "type": "send_message",
  "session_id": "web:default",
  "content": "Summarize today's telemetry",
  "tool_choice": null,
  "references": [{"type": "file", "target": "src/app.py"}]
}
```

### @-references

Both `POST /api/chat/send` and the WS `send_message` command accept an optional
`references` list — the daemon half of the composer's `@` chips. The client
**names** the reference; the daemon **reads** it, on this host, before the turn
is queued. Each resolved reference becomes its own text block persisted with the
user turn (the same blocks path as image uploads), so history shows exactly what
the model was given.

| `type` | `target` | Resolves to |
|--------|----------|-------------|
| `file` | path, relative to the session scope (absolute allowed if inside it) | the file's text, capped at 256 KB (`truncated="true"` past that); binary files refused |
| `diff` | optional git revision or range (`HEAD~1`, `main...HEAD`); empty = working tree vs index | `git diff` in the session scope, capped at 128 KB |
| `url` | `http(s)://…` | the page as compact text via the same fetcher and SSRF guard as `web_fetch`, capped at 64 KB |

Scope follows the session: a session with a workspace bound
(`PUT /api/sessions/{id}/workspace`) resolves `file` and `diff` inside that
workspace and nowhere else; without one, the `/api/files` browse root is used
(plus any configured `security.workspace_root`). Denied paths are the gate's own
list — a path `read_file` could not read cannot be `@`-referenced. At most 16
references per message.

Failures are loud: REST answers `400` (malformed / bad ref / binary), `403`
(outside scope, denied path, private address), `404` (no such file, not a git
repo), `502` (fetch failed) or `503` (workspace lookup unavailable) with
`{"error", "kind"}`; the WS path sends an `error` frame with the same `kind` and
does not queue the turn. References cannot be attached to a slash command.

### Server → client messages

Chat lifecycle:

| Type | Purpose |
|---|---|
| `connected` | Auth accepted; connection metadata |
| `subscribed` | Subscription ack. `server_capabilities` lists what this daemon can do for the client: `voice_input` when an audio `chat_upload` can be transcribed here (`stt.url`, `whisper.url` or an approved voice box is set, or a local Whisper engine and ffmpeg are installed); `push_node_pub` when APNs push is on and the node has a key, meaning every push body this daemon sends carries `node_pub`, the node's public key (base64 of 32 raw bytes, the same value as `node_pub` in `GET /api/status` and the identity challenge), so a phone paired with several instances knows which one sent it. A daemon without `push_node_pub` does not send the field. `approval_by_id`, always: `GET /api/approvals/{request_id}` exists (it says the route is there, not that approvals are switched on; with no approval queue every id is a 404). `job_activities` when APNs push is on: the daemon takes a push-to-start token (`PUT /api/devices/{id}/activity-start`) and starts `JobActivityAttributes` Live Activities for long jobs. `bot_news_push` when APNs push is on: a bot with `notify: news` (in `GET /api/bots`, set with `PUT /api/bots/{id}`, `none` by default) sends the owner's devices a quiet push (`category: BOT_NEWS`, `bot_id`, `session_id` when it is a plain one, and `failed: true` when the run broke off) when a run nobody is watching ends ([which runs, and what it holds](../design/bots.md#news-a-quiet-push-when-a-run-ends)). `usage_provider`, always: `GET /api/usage` rows and their `billing_breakdown` segments carry `provider` and `plan`. `toolsets`, always: `GET /api/sessions/{id}/toolsets` exists. `turn_waiting`, always: waiting and held messages, `send_on` and `GET /api/sessions/{id}/waiting` ([Waiting and held messages](#waiting-and-held-messages)) |
| `workspace_git_changed` | Owner devices watching a session: the git state of its work folder changed since a client last read it. `{session_id, read_at}` only, no state: fetch `GET /api/sessions/{id}/git`. Sent after a turn ends, after a tool call in the session, when the workspace binding changes, and every 30 s for a session an owner device is watching; at most one per session per 2 s. Not in the durable event feed. Needs the `git/1` capability |
| `chat_message` | A complete message (user echo, assistant reply, or slash-command result). A user echo carries `waiting: true` when the message waits behind a running turn. A `role: "system"` line with `notice: "drift"` is the drift line ([Waiting and held messages](#waiting-and-held-messages)) |
| `turn_waiting` | A session's unanswered messages changed: `{session_id, running, waiting, held}` ([Waiting and held messages](#waiting-and-held-messages)) |
| `chat_delta` | Streaming token delta |
| `agent_state` | Agent thinking/idle state changes (carries `session_id`) |
| `agent_progress` | Liveness pulse every **3 seconds** while a turn runs: `phase` (`thinking`, `compacting`, `generating`, `tool`), `tool_name`, `round`, `chars`, `tool_calls`, `elapsed_s`. Samples what the turn is actually doing, so "still alive" is never a guess — and the pulse is cancelled before the turn finalizes, so a heartbeat can never outlive its turn |
| `context_compaction` | A compaction pass in this turn, while it runs (session-scoped; `session_id`, `message_id` of the turn's reply). `stage`: `start` (a summary is about to be written; `chunks_total`), `progress` after each summarizer call (`chunks_done`, `chunks_total`, `progress` 0–1), then `done` (`tokens_before`, `tokens_after`, `duration_ms`, `converged`) or `failed` (`reason`, `duration_ms`). `noop` is sent once when the session is over the line and nothing can be compacted. Every frame carries `tokens_before`, `threshold`, `threshold_source` and `trigger` (`threshold` or `projected`). `chunks_total` counts summarizer calls (the chunks plus a combine) and can grow if the parts need a further combine round. A pass that reuses an earlier summary takes no time and sends nothing. Token counts are in the serving model's tokens: the compactor's chars/4 estimate scaled by the ratio the server's own count showed for this session's earlier prompts (never below 1) |
| `tool_call_start` / `tool_call_end` | Live tool-call boundaries |
| `chat_done` | Turn finished. A user-stopped turn broadcasts the `interrupted: true` variant. `served_by` names the model that answered, when one did |
| `interrupt_ack` | Reply to an `interrupt` frame (requesting socket only): `{session_id, stopped, held}` |
| `send_on_ack` | Reply to a `send_on` frame (requesting socket only): `{session_id, sent}` |
| `error` | Turn or frame failure, **structured**: `{session_id, message, kind, provider, status, hint}`. `kind` is a stable machine token (`billing`, `auth`, `rate_limit`, `timeout`, `unreachable`, `provider_error`, …), `hint` is one actionable sentence. Redaction guarantee: only the request URL's **host** is ever echoed — never paths, query strings, or credentials (some providers pass API keys as `?key=`) |

SignalBus fan-out (broadcast to all authed clients; payloads carry `session_id` where relevant):

| Type | Purpose |
|---|---|
| `sentinel_signal` | Sentinel memory-pipeline events |
| `dream_start` / `dream_phase` / `dream_complete` | Dream-cycle progression |
| `skill_created` / `skill_refined` | Learning-system skill events |
| `memory_updated` | Memory file changes |
| `curator_report` | Weekly curator consolidation report |
| `coding_round` / `coding_tool` / `coding_acceptance` / `coding_complete` / `coding_stream_error` | Coding-run live stream: per-round progress (with a run-unique `seq` — `round_index` restarts per episode), per-tool-call detail attributed to its round, the ground-truth acceptance verdict per episode, terminal verdict, non-fatal stream interruption |

Pairing requests, sent **only to operator sockets** (the global token or an owner device; never to a scoped device, and never through the SignalBus), because they carry a source address and a match code. They name no session, so a plain broadcast would reach every device: the bridge sends them with a targeted send instead.

| Type | Purpose |
|---|---|
| `pairing_pending` | A device is asking to join. `payload`: `request_id`, `device_name` (render as text, never markup), `platform`, `source_ip`, `match_code`, `created_at`, `expires_at`, `ttl_seconds`. A socket that connects later is sent one per request still waiting, oldest first, right after `connected`; a frame can arrive twice if a request lands mid-connect, so key on `request_id`. |
| `pairing_resolved` | It was decided, withdrawn or ran out. `payload`: `request_id`, `resolution` (`approved`, `denied`, `expired`, `canceled`), `by` (`beacon`, `telegram`, `cli`, `requester`, `system`), `resolved_at`. Retract the prompt. |
| `owner_code` | An owner code (`oara pair --owner`) was `issued` or `redeemed` (`locked` is no longer sent: wrong guesses do not end a code). `payload`: `event`, `code_id`, `expires_at`, `redeemed_by` (`null`, or `{id, name, platform, source, this_host}` once redeemed (`this_host`: the redeemer was on the daemon's own machine, by the same test that gates minting, so a relay on this machine is not this host): the new owner device and the address it came from). Never the code or a token. Show it: "An owner code was issued on the Prometheus machine", "'Alex's MacBook Pro' (192.0.2.77) is now an owner device". |

Skill-draft lifecycle events (`skill_draft_created` / `skill_draft_accepted` / `skill_draft_rejected` / `video_ingest_failed`) ride the `sentinel_signal` channel — watch its `kind` field.

## Building a client

The sync contract is deliberately simple: **`message_id` is the durable LCM rowid — monotonic, unique, and restart-stable — and it doubles as the sync cursor.** `GET /api/sessions/{id}/messages?since=<message_id>` returns only rows after your cursor, and every response includes a top-level `watermark` (the session's current max `message_id`) so a client knows it is caught up even when an incremental read comes back empty. Session rows from `GET /api/sessions` carry the same `watermark`, so one list call tells you which sessions have news. A malformed `since` is a **400**, never silently ignored. Key on `message_id` and order by it, not by `timestamp` or `ordinal`. `timestamp` repeats: a whole turn can share one. `ordinal` is the message's prompt position (`turn_index`), unique within its session once the daemon has run its one-time `lcm.db` migration (at its first start on 0.9.5 or later; earlier builds wrote repeats). It is still not the order rows were stored in: a message sent mid-turn can be stored before the rest of its turn, so `ordinal` order and `message_id` order can differ.

## Ports & remote access

- REST: **:8005**. WebSocket: **:8010**. Both listen on the address `web.bind` names. **A new install writes `web.bind: 127.0.0.1`, this machine only.** A config with no `web.bind` listens on **every interface (`0.0.0.0`)**, which is what reaching the daemon over Tailscale or a LAN needs, so an existing install is never changed for you.
- Beacon expects exactly these two ports on the daemon host — they are not currently negotiated.
- Both are reachable over Tailscale, which is the intended remote-access path (e.g. Beacon Desktop on a laptop talking to the daemon box); the bearer token and WS first-frame auth are what stand between the ports and the tailnet.
- **TLS only in home-network mode.** With `network.home_network: true` and a bind beyond loopback, the LAN is served over TLS on **:8006** (REST) and **:8011** (WebSocket), `web.tls_api_port` and `web.tls_ws_port`, with a certificate over the instance key, and plain HTTP stays on 127.0.0.1. Otherwise there is no TLS: the traffic is plain HTTP and `ws://` on whichever interface you name, and on `0.0.0.0` the bearer token is the only access control for everyone who can reach the machine's network address. The daemon's startup log says so (once) when it is listening on every interface, and `oara doctor` warns when `web.bind` is **unset** and the daemon would listen on every interface. A `0.0.0.0` you set yourself is your decision: doctor reports it as plain HTTP on all interfaces and does not warn.

- **HTTPS over Tailscale** (`web.tailscale`, set up with `oara tailscale setup`): the daemon stays on 127.0.0.1 and `tailscale serve` answers the tailnet over HTTPS with the machine's own certificate. The loopback Host check then also accepts the machine's tailnet name, but only on a request relayed exactly the way Serve relays it (a loopback peer, `Host` and `X-Forwarded-Host` both that name on the configured port, one tailnet `X-Forwarded-For`); that tailnet address becomes the request's client, and such a request is never "this machine". Off without an API token, or with a `web.trusted_proxies` entry covering loopback. Pairing answers through Serve carry `https://`/`wss://` on the name and `tls: {"trust": "ca", "host"}`. See [HTTPS over Tailscale](install.md#https-over-tailscale-tailscale-serve).
- **Forwarded headers are not believed unless you name the proxy.** The address every rate limit and every same-machine check uses is the TCP peer. `X-Forwarded-For` and `X-Forwarded-Proto` are ignored, so a client cannot choose its own address by sending a header (uvicorn's default would have believed them from anything on 127.0.0.1). If a reverse proxy other than `tailscale serve` fronts the daemon (a tunnel, nginx), name it in `web.trusted_proxies` (addresses or networks, e.g. `["127.0.0.1"]`); for `tailscale serve` use `web.tailscale` instead, never a loopback entry here; an entry that would believe everyone, such as `*` or `0.0.0.0/0`, is ignored with a warning. A proxy on this machine that is **not** named makes every request look like it comes from 127.0.0.1. Behind a TLS-terminating proxy, `X-Forwarded-Proto` is also only believed from a named proxy.

### Listening on this machine only

One setting covers all three listeners — the REST API, the WebSocket bridge, and the setup-mode server (whose pairing endpoint is reachable, protected only by the one-time code, for up to 15 minutes):

| Source | Example |
|---|---|
| `oara daemon --bind ADDRESS` | `oara daemon --bind 127.0.0.1` |
| `PROMETHEUS_WEB_BIND` (process environment, or the env file) | `PROMETHEUS_WEB_BIND=127.0.0.1` |
| `web.bind` in `prometheus.yaml` | `web: {bind: "127.0.0.1"}` |
| *(none of the above)* | `0.0.0.0` — what a config with no `web.bind` has always done |

Highest wins, in that order. Setup mode has no config yet, so it honours the flag and the environment; `POST /api/setup/configure` then writes `web.bind` into the new config: the address you chose with `--bind` or `PROMETHEUS_WEB_BIND` (`0.0.0.0` included), so the real daemon — in the same process or after a restart — listens where setup mode did, and `127.0.0.1` when you chose none.

**New installs, existing installs.** `oara setup` (fast path and wizard) and setup mode's `configure` write `web.bind: 127.0.0.1` into a config that is **new**. A rerun on a config that already exists never changes it: an unset `web.bind` stays unset, a chosen one is kept. `oara setup` replaces the file, so it carries your `web.bind` across; the wizard edits the file in place.

**A headless box set up remotely.** Setup mode listens on this machine only unless you choose otherwise, on every install kind: its pairing route has no other lock than the six-digit code, so on every interface anyone on the network who guessed it would become the owner, and five wrong guesses lock the real owner out until a restart. To set a box up from Beacon on another machine, start it with `oara daemon --bind 0.0.0.0` (or set `PROMETHEUS_WEB_BIND`; the container image does): setup mode then listens on every interface, and `configure` writes the address as chosen, so the box stays reachable once setup finishes. With nothing chosen, `configure` writes `web.bind: 127.0.0.1`.

An address is an IPv4 literal, an IPv6 literal (`::1`), or `localhost` (which means `127.0.0.1`; spell `::1` for IPv6 loopback). Anything else — a host name, a port, a mask — makes the daemon **refuse to start** with a message naming the setting; it never falls back to a wider address.

On a loopback address the daemon also refuses any request whose `Host` header is not `localhost`, `127.0.0.1` or `[::1]` (any port), on the REST API, on the WebSocket handshake and on the setup server. That closes DNS rebinding, where a web page in your own browser reaches a loopback-only service under an attacker's host name. Reach it as `http://localhost:8005`, not by the machine's name; a local reverse proxy in front of it must forward `Host: localhost`, except `tailscale serve` with `web.tailscale` (above). A wide or specific-interface bind has no Host restriction.

## Per-turn MCP headers

An app in front of Prometheus can pass a short-lived token for its own tool server with each request, instead of leaving a standing credential on the machine. `POST /api/chat` and `/v1/chat/completions` accept:

```json
{"mcp_headers": {"<server>": {"Authorization": "Bearer <token>"}}}
```

- The headers go to the named MCP server only, on that turn's tool calls only. Each such call opens its own connection, with the server's stored headers plus these (these win). The server's shared connection never carries them, so another turn can't.
- They are never shown to the model, written to the conversation, logged or stored.
- A turn that sends none uses the server's stored headers.
- The request is refused with a `400`, before the turn runs, when a server name isn't a configured MCP server, the server isn't reached over HTTP (a stdio server has no request to put a header on), or a header name or value is malformed. The error names the server or header, never a value.

