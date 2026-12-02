# Prometheus Extension Hooks (Minimal Companion Contract)

Status: implemented on `feat/extension-hooks` (opt-in via `extensions:` in `prometheus.yaml`).

## Why out-of-process Extensions
Extensions like **OAra Gym** (local fine-tuning & gating) and **OAra Voice** (two-way speech) carry heavy GPU/ML/audio dependencies and control optional host resources. Running them as separately installed, separately permissioned companion services keeps `OAraLabs/Prometheus` lean and enforces the **zero in-process third-party code** invariant.

## Configuration (`prometheus.yaml`)
Disabled by default. Each Extension declares its read endpoint and (optionally) a separate write/control endpoint:

```yaml
extensions:
  gym:
    enabled: true
    kind: gym
    url: http://127.0.0.1:18097
    token_env: OARA_GYM_READ_TOKEN
    control_url: http://127.0.0.1:18098
    control_token_env: OARA_GYM_CONTROL_TOKEN
    status_path: /v1/status
    timeout_s: 5.0
```

## Security invariants
1. **Operator-only routes:** Every `/api/extensions/*` route is classified `OPERATOR_ONLY` in `prometheus.web.route_access`. Ordinary chat-scoped phones receive `403 operator_only`.
2. **Loopback by default:** Non-loopback URLs are rejected at load time unless `allow_remote: true` is set explicitly; embedded URL credentials are always forbidden.
3. **Separated read vs. control:** Read calls (`manifest`, `health`, `status`) hit `url` + `token_env` only. Control calls (`control/intent`, `control/confirm`) hit `control_url` + `control_token_env` only and return `403 control_not_configured` when `control_url` is unset.
4. **Zero address/secret leakage:** Public responses never expose backend URLs, bearer tokens, or env var names.
5. **Consent-gated trace export:** `GET /api/extensions/traces/export` refuses when `infrastructure.telemetry_enabled: false`, returns metadata/counts only by default, and restricts `include_text=true` to loopback callers.

## Companion service contract (what an Extension implements)
- `GET /health` → `200 {"status": "ok"}`
- `GET /integration/manifest` → `200 {"schema": "prometheus-extension-manifest/1", "name": "...", "version": "...", "kind": "...", "capabilities": [...], "scopes": [...]}`
- `GET /v1/status` → read-only JSON status object (counts, enums, timestamps — no raw trace text)
- Optional separate control listener:
  - `POST /v1/control/intent` → dry-run plan returning `intent_id`, `plan_sha256`, summary, `expires_at`
  - `POST /v1/control/confirm` → executes only when `intent_id` and `plan_sha256` match an unexpired, unconfirmed intent

## Read proxy, approval cards and remembered targets

An Extension can also stand behind an MCP server whose tools act on things (devices, records). Four generic pieces support that; none of them is specific to one integration.

```yaml
extensions:
  devices:
    url: http://127.0.0.1:18124
    token_env: DEVICES_READ_TOKEN
    mcp_server: devices          # the MCP server whose calls this Extension previews (required for previews)
    read_paths: [/v1/items, "/v1/actions/{request_id}", /v1/approval-preview]
```

- **Read proxy.** `GET /api/extensions/{name}/v1/{subpath}` (operator only) proxies a read to `url` with the read token, and only for a path that matches `read_paths` (from config, or the Extension's own manifest; templates are `/v1/...` with `{name}` segments). Every segment of the path must be letters, digits, `.`, `_` or `-`, and not `.` or `..`. A path with an empty segment or a `%` left after the web layer's decoding is refused, not normalised, so the path sent is the path checked. The client's own headers are never forwarded, redirects are not followed, and proxy settings in the environment are ignored.
- **Approval card.** When an MCP call needs approval and exactly one Extension names its server in `mcp_server` (an Extension's own name ties it to no server) and declares `/v1/approval-preview`, Prometheus asks the Extension to describe the call and attaches a card to the request: `tool` and `targets` from the call's own arguments, and the Extension's description under `extension_preview`, marked `untrusted` and labelled as the Extension's. `preview_matches_call` is false when the Extension describes other targets than the call names. The card is the owner's: scoped devices get the request without it (REST and WebSocket), and it is never stored with the event.
- **Remembered targets (`kind: tool_target` grants).** Answering "always" can remember one target for one tool, exactly. The target is read from the call's arguments (`entity_id`, `target`, `resource_id` or their plurals; a call that uses more than one of these keys, nests them or pads them has no target and is always asked). It is remembered only when the Extension's preview lists exactly that target and calls it `ordinary` (or `sensitive` and `relaxed`), never for a wildcard (`all`, `*`), a string a server could split (a comma or whitespace in it), several targets, or a request the owner's critical lists (`push.critical_tools`) mark critical. The grant holds the tool, the target string (no case folding) and a digest of the target's key and shape and every other argument: a later call matches only with the same other arguments, only on the owner's own turn, and never for a tool on the owner's critical list.
- **Approval request id.** An approved call to an HTTP MCP server carries `X-Prometheus-Request-Id`, the id of the request the owner answered, set by Prometheus for that call alone. A chat request's `mcp_headers` may not set any `X-Prometheus-` header. The id is not a secret and not proof of approval: an Extension must not act on it alone.
- **`unattended_safe_tools`** (an MCP server setting in Prometheus's own MCP server store, never read from an Extension or the server) names the tools a scheduled, unattended run may be offered; `filter_unattended_mcp_tools` applies it, fail closed. Nothing calls it yet: it is for scheduled runs to come.
- **`answered_on`** on `approval_resolved` names the surface the answer came from (Telegram, a device's name), for an "Answered on ..." notice.
