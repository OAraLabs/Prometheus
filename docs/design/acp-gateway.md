# The ACP agent gateway: the daemon's ACP endpoint + the editor shim (experimental, off by default)

Design, 2026-11-27. This note says what the A4-1 gateway is, what the
`prometheus acp` shim does, how a client pairs, and — explicitly — what is
NOT built yet. Read against `docs/design/acp-core.md` (the pinned protocol
core, #957), `docs/design/acp-approval-channel.md` (the approval rule, #959),
`docs/PAIRING-APPROVAL-API.md` (pairing/0.2) and
`docs/contracts/device-scoping.md` (device-scoping/1.3). Plan: track A4,
approved in design review 2026-11-26 with four changes folded in.

## 0. In brief

- One daemon, one runtime. The editor's ACP agent is a **running daemon's
  endpoint**, not a second Prometheus: the shim relays, the gateway owns
  the agent role, and every future turn runs through the real loop and gate.
- **Everything ships OFF.** `acp.agent.enabled` defaults to false and is
  literal-true only (`acp/agent_gate.py`): with it off there is no gateway
  construction, no `prometheus/acp/` import on any daemon path, and `/acp`
  answers the same zero-frame 4401 close an unauthorized socket gets.
- **Real turns, cancel, and approvals (A4-2/A4-3):** `session/prompt`
  refuses while paused (without mutating history), inserts the user message
  durably, and enqueues a per-session FIFO turn through the real agent loop,
  streaming `session/update` notifications and routing ordinary approvals
  once-only to the editor while keeping critical approvals and persistent
  grants on Beacon (§5–§6).
- **Trust: a paired editor runs with the owner's full agent powers.** An
  ACP turn is an ordinary turn of the owner's agent: the owner's persona,
  memory, `lcm_*` search over every session, wiki, MCP tools, `cron_*` and
  `sessions_*` are all in reach, and read-only tools need no approval. The
  device scope limits the API, not the model. **Pair only editors you
  control.** A held `acp` capability profile (a small tool set, no memory or
  session search, its own bootstrap) is planned for the next release; until
  then the gateway stays off by default.
- **Platform gate:** `/acp` accepts ONLY devices paired with platform
  `acp`. A phone, desktop or owner credential is refused with the named
  error `acp_platform_required` BEFORE any session surface exists.
- **Per-client credentials (D14):** the shim pairs through the existing
  approve-to-pair flow and stores its OWN device token, keyed by
  (daemon base, client name). It never reads the daemon's API token.

## 1. Shape

```
Editor (T3 Code / Zed)
  │ stdio: ACP v2 NDJSON
  ▼
prometheus acp  (shim; relay only — cli/acp.py)
  │ WebSocket: one ACP frame per text message,
  │ first-frame auth {type:"auth", token:<client credential>}
  ▼
Daemon /acp path on the EXISTING WS bridge port (web/ws_server.py)
  │ in-process: AcpConnection (acp/gateway.py)
  ▼
SessionMap (#957) → LCM conversation store (the same one every surface uses)
```

- `/acp` is a new **path** on the existing bridge listener, not a new port:
  `web.bind`, the loopback Host guard and the TLS story apply unchanged
  (`web.ws_port`, default 8010; `web.tls_ws_port` 8011 in home-network mode).
- **Remote transport caveat:** ACP v2 Preview has no standard remote
  transport and this design does not invent one. The WebSocket hop is
  Prometheus's own daemon-API surface (device-scoped, TLS-capable); ACP is
  spoken at the two edges (editor↔shim stdio, shim↔gateway frames).

## 2. The gateway (`src/prometheus/acp/gateway.py`)

One `AcpConnection` per authenticated socket. Auth is the bridge's own
first-frame machinery (`_authenticate`), reused verbatim; the connection
NEVER joins the bridge's `_clients` broadcast set — an ACP client receives
only its own ACP frames. Its identity stays in `_ws_identity` so the
registry's revoke listener closes the socket (4401) like any device socket.

Methods wired in A4-1:

| Method | Behavior |
|---|---|
| `initialize` | v2-only negotiation via `acp.negotiation`: an offer ≥ 2 selects 2 (65535 included — our highest, never an echo); an offer < 2 gets `-32022` with `data: {requested, supported}`; a malformed `protocolVersion` gets `-32602`. Connection state: session work before a successful initialize is `-32600`; initialize may repeat (a failed one may be retried) until another request follows a successful one — that repeat is `-32600`. Agent capabilities advertise `session.delete` only — honest about what exists. |
| `session/new` | Params and `cwd` validated FIRST through `context/workspace.validate_workspace_path` with the daemon's `security` config (no ownership mint or store write on bad params: relative paths, `/`, denied paths, and non-directories are `-32602`), then `acp:<uuid>` minted and CLAIMED via `SessionAccess.mint`. Valid existing directories are bound in `session_workspaces`; absolute paths that do not exist on this host (e.g. a remote editor) are accepted unbound and kept in `acp_session_cwds` for `session/list` display only. |
| `session/list` | `SessionMap.list_sessions` filtered to the device's owned ids (not-yours is not-there). A `cwd` filter matches only the SAME normalized directory (subdirectories don't; a relative filter is `-32602`). Displays the client's reported `cwd` even when the session runs unbound. No pagination is implemented, so no cursor was ever issued: any `cursor` is `-32602`. |
| `session/resume` | Validates `cwd` through `validate_workspace_path` (same rules as `session/new`; a nonexistent remote `cwd` leaves the session unbound and updates display `cwd` only) and validates `replayFrom` BEFORE mutating stored state. Wire ordering per the pin: history `session/update`s → `replay_complete` marker → response. Live updates for a replaying session are buffered and flushed after the marker. `replayFrom` is judged on the WIRE shape: only `{"type": "start"}` replays; malformed (`{}`, a bare string, a non-string type) or unsupported cursors are `-32602`, never a silent no-replay resume. A deleted session is `-32002` with `data.sessionId` until it speaks again. |
| `session/delete` | Tombstone through `SessionMap`. A never-existent `acp:` id succeeds silently (the schema's SHOULD — success confirms nothing); an EXISTING foreign id still gets `-32002` (success there would confirm existence). Re-delete / resume / prompt of a deleted-and-quiet session is `-32002` with `data.sessionId`. |
| `session/prompt` | Refuses while paused before any store write; inserts durably (`SessionMap.insert_prompt`, durable idempotency), acknowledges `messageId`, and enqueues a per-session FIFO turn when a turn runner is wired (§5). |
| `session/cancel` | Cancels the active turn/worker for the session, awaits teardown, drains queued prompts, and withdraws ordinary pending approvals (§5). |
| anything else | `-32601`, including `session/close`. |

Security rules enforced per request, in addition to the bridge's auth:

1. **Platform gate** (`platform_allowed`): registry platform must be
   exactly `acp`. The global API token and owner devices are refused too.
   The mirror rule holds on the bridge path: an `acp` credential on the
   normal bridge socket is refused before any session surface.
2. **Liveness per request**: every request re-checks the device registry
   (`revoked_at is None`). The revoke listener's socket close is async; a
   frame already in flight must not execute after revoke.
3. **Ownership before existence**: a `sessionId` the device does not own
   answers `-32002` BEFORE any store lookup that could leak whether it
   exists. A non-`acp:` id is `-32002` too — this surface only knows its
   own namespace.

Scoping: `acp` is in `DAEMON_GATEWAYS` (`web/session_scope.py`), so no
other device can claim an `acp:` id. The permission origin of an `acp:`
session is `system` (unrecognized prefix → the strict default) — deliberate:
an ACP client is not the owner at the keyboard. `acp:` is NOT added to
`_USER_SESSION_PREFIXES`.

## 3. The shim (`src/prometheus/cli/acp.py`)

`prometheus acp [--daemon URL] [--name NAME] [--credential PATH]`
(plus the CLI's global `--config`). Editors configure it as a local ACP
command; argv only, no shell.

- **Attach, never start.** `GET /api/hello` probe (3 s) at the resolved
  base; no daemon → one stderr line (`no_daemon`) and exit 1. The shim
  never spawns a daemon, never runs setup, never writes config, never
  reads the API token or the env file.
- **stdout carries ONLY ACP frames.** The match code, waiting messages and
  every diagnostic go to stderr; `acp` is in `_QUIET_CONSOLE_COMMANDS` so
  console logging cannot corrupt the frame stream.
- **The relay validates, never answers.** Each stdin line is parsed with
  `acp.framing.parse_frame` only to validate (malformed → JSON-RPC error
  where an id is recoverable, else dropped with a stderr note), then
  forwarded verbatim. The gateway re-parses authoritatively — the shim is
  not a trust boundary. `initialize` is forwarded like everything else.
- **Transport failure is an answer, not a hang.** Unreachable daemon,
  refused auth, pin mismatch, socket death: every in-flight client request
  gets a JSON-RPC internal error, then the process exits non-zero. On
  stdin EOF the relay drains in-flight requests (bounded, 5 s) before
  closing, so a piped stdin never truncates the response stream.
- **Address classes** (pieces contract §5): plain HTTP only to loopback or
  a mesh-VPN address (`plaintext_not_allowed` otherwise); TLS verifies the
  SPKI pin captured at pairing on every connect (`tls_pin_mismatch` on a
  changed pin). Named refusals: `no_daemon`, `plaintext_not_allowed`,
  `tls_pin_mismatch`, `auth_refused`, `pairing_refused`.

## 4. Pairing and credentials (D14)

The existing approve-to-pair flow (pairing/0.2 §4) is reused exactly — no
new pairing mechanism. The shim's first run with no stored credential:

1. generates an X25519 keypair;
2. `POST /api/pair/requests` with `platform: "acp"` (the one new platform
   value) and `match_code_version: 2`;
3. prints the 4-digit match code to stderr; the owner approves in Beacon
   like any device;
4. polls every 2 s with `X-Pairing-Secret`, unseals the token via
   `config/pair_seal` (never reimplemented), `DELETE`s to acknowledge;
5. stores `{token, device_id, endpoints, tls pin, node_pub, instance_id}`
   in `~/.prometheus/acp-client/<sha256(daemon-base\0client-name)>.json`,
   0600 file in a 0700 dir.

**Per client by default** (Will's reviewer): the key is (daemon base,
client name) — two editors pair separately, are revocable separately, and
each is named in the audit. Two processes with the SAME name against the
same daemon share one credential (one client, one pairing).
`--credential <path>` lets an owner place a file explicitly. The default
`--name` is `ACP client (<platform>)` — no machine names (public-repo
rule). A macOS Keychain backend is a named follow-up, not built here;
`--help` says the credential is a 0600 file.

The registry keeps `acp` (`registry_platform` widened from `ios|macos|other`
to `ios|macos|acp|other`) because the platform gate reads it. Beacon needs
no functional change: prompt, approve/deny, match-code compare and device
list already work for any platform value; the cosmetic `acp` label lands
in beacon-desktop separately.

**Unapproved client cannot connect:** before approval there is no token;
auth refuses the socket with zero frames. Revocation cuts a live client
off for free: `DeviceStore.revoke` → the registry listener closes its
sockets (4401), the next auth answers refused, and the per-request
liveness check stops any in-flight frame.

## 5. Approval routing & disconnect rules (A4-3, binding)

Implemented in `src/prometheus/acp/gateway.py` and wired through `WebSocketBridge`:

- **(c) Approval outcomes + turn fate on disconnect.** Client selects
  `allow_once` → `queue.approve(..., scope="once")` (once-only, zero grants).
  Client selects `reject_once` → `queue.deny`. Client silent (socket alive) or
  returns `cancelled` → the gateway stops waiting on the client and the request
  STAYS PENDING in Beacon (the queue's own timeout applies); silence is never
  a denial. Socket death → CANCEL all active turns for the connection and
  WITHDRAW its ordinary pending requests (never deny). Critical requests are
  never denied by silence or disconnect. Turn fate on disconnect: cancelled,
  never headless.
- **(d) Ownership assert before approve.** Before calling
  `ApprovalQueue.approve()`, the gateway ASSERTS the action's session is
  owned by the connected client (`SessionAccess` on `action.session_id`)
  — defense in depth beyond the notification filter. The queue (#959)
  remains the ONE enforcement site for critical-refusal, once-only and
  grant-refusal; the assert is an additional guard, not a replacement.

Also standing from D13/#959: critical requests are offered to an ACP
client with reject-only options and stay pending for a person in Beacon;
an ACP approval is once-only and never creates a grant.

## 6. Turns, streaming, cancel (A4-2) and remaining gaps

- **Turns & streaming (wired in A4-2):** `session/prompt` inserts idempotently
  and enqueues on a per-session FIFO worker when `session_mgr` and `loop_context`
  are wired. Stream events map to ACP v2 `state_update` (`running`, `requires_action`,
  `idle` with `stopReason`), `agent_message_chunk`, `tool_call_update`, and
  `usage_update`. Idempotent retries return the original `messageId` without
  running a second turn.
- **`session/cancel` (wired in A4-2):** cancels the active turn, clears queued
  prompts for the owned session, emits `state_update(idle, stopReason="cancelled")`,
  and withdraws ordinary pending approvals. Pause Everything cancels active ACP
  turns and refuses new ones while paused.
- **Remaining gaps:**
  - **`session/close` answers `-32601`**; capabilities advertise only what
    is wired (`session.delete`).
  - **No plan updates, no child sessions** (the loop emits no plan event;
    the pin's child-session API needs its own mapping PR — plan §f).
  - **No Keychain backend** for the credential (0600 file for v1).
  - **No discovery** in the shim: an editor config is an explicit owner act
    (`--daemon`), like typing an address for a piece.

## 7. Tests

- `tests/test_acp_gateway.py` (31): platform gate by name (phone token,
  global token, owner), refusal before any session surface, acp
  credential refused on the bridge path, unapproved zero-frame 4401,
  v1 refusal, mint ownership, cross-device/non-acp `-32002`, list
  filtering, prompt insertion without a turn, cancel no-op, `-32601`,
  resume ordering + marker + buffering + `-32602`, delete tombstone,
  revoke (socket close + in-flight + reconnect), gate off → no surface,
  bridge unchanged, template off, import probe.
- `tests/test_acp_shim.py` (21): credential keying/perms/corrupt file,
  address classes, port mapping, bad URLs, pairing end-to-end over the
  real routes (platform `acp` reaches the registry; denied pairing named),
  relay round-trip over a REAL local WS server, malformed-line handling,
  transport-failure internal errors, no-daemon exit, revoked credential
  exit, default name carries no machine name.
- The TCK v2 conformance suite drives the real shim over stdio against a
  real daemon (gate receipt kept with the PR; A4-1's honest skips are the
  unwired methods above).

Source: novel code for Prometheus, 2026-11-27.
