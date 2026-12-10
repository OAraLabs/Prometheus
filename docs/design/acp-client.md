# The ACP client side: driving outside agents through the gate

Design, 2026-11-25. Prometheus as an ACP CLIENT. This note
says what the driver does, what it refuses, and where every permission
request goes. The protocol core is `docs/design/acp-core.md` (PR #957);
the approval rule for ACP-borne ANSWERS is `docs/design/acp-approval-channel.md`.

## 0. In brief

- Prometheus launches an outside agent (Claude Code first) as a subprocess
  speaking ACP v2 over stdio, sends prompts, streams the agent's updates.
- The agent's `session/request_permission` requests go through **the same
  gate** as Prometheus's own tool calls — never answered by the driver
  alone.
- **Exactly what Prometheus's own calls get (D13 as written)**: a gate
  ALLOW (a grant covers it, an allowlisted read, …) answers the agent's
  `allow_once` option directly, no queue — audited like any gate-allowed
  call, with a row naming the outside agent. A gate APPROVE goes to the
  owner's approval queue; anything the gate escalates goes to Beacon
  through the queue.
- The registry of drivable agents ships **EMPTY**; each entry is an explicit
  operator grant in `acp.clients`. Nothing outside the registry launches.
- **Hard-disabled for machine/benchmark sessions** (`bakeoff:`, `eval:`,
  `gym:`, `smoke:`, `coding:`, `system`): a driven agent has real side
  effects, never fixture material.
- OFF by default: nothing here is imported unless `acp.enabled` is true.

## 1. Layers (`src/prometheus/acp/client/`)

| Module | What it owns |
|---|---|
| `connection.py` | The client half of the NDJSON connection: requests out (ids matched), notifications to an observer, the agent's own requests answered through a handler. No permission handler → every ask answered `cancelled` (fail closed). |
| `registry.py` | `acp.clients` → named argv entries (rejecting empty or leading-`-` `command[0]`) plus optional `env` (variable names only, never `PROMETHEUS_*`) and `state_dirs` (writable agent state dirs, refusing `/`, `$HOME`, `~/.prometheus`, `~/.ssh`, `~/.gnupg`, `~/.config/prometheus`, and daemon config/data/node dirs), plus `acp.private_paths` (operator-declared paths hidden from outside agents, default `[]`; a malformed or unreadable config file fails closed rather than falling back to the empty list). A malformed entry never half-registers. A command string is shlex-split, never shell-executed. |
| `driver.py` | One driven session: required validated absolute `cwd`, launched behind kernel confinement with **both read and write floors REQUIRED** (fail closed if either is off or unavailable). On Linux, uses a dedicated bubblewrap namespace (`--die-with-parent --unshare-user --unshare-pid --ro-bind / / --proc /proc --dev /dev` + `/dev` remount, private `--tmpfs /tmp` and `--tmpfs /var/tmp`, writable worktree and declared `state_dirs` only — never inheriting `security.bash_write_allow` or host `~/.cache` — read-only permission settings and git metadata pins, then `--tmpfs` over `~/.prometheus`, `~/.ssh`, `~/.gnupg`, `~/.config/prometheus`, daemon config/data/node dirs, runtime dirs, and `acp.private_paths`, and `--ro-bind /dev/null` over secret files `~/.config/*/*env`, MCP store, and xAI OAuth). On macOS, uses a dedicated Seatbelt (`/usr/bin/sandbox-exec`) profile enforcing the same read hiding, write floor (worktree + declared `state_dirs` + a per-driver private `TMPDIR`, never `security.bash_write_allow`), read-only settings (`settings*.json` glob deny for edits and creates) and git metadata pins, `(deny process-info* (target others))`, and IPC launch denials (`lsopen`, `appleevent-send`, `job-creation`, and `launchservicesd`/`appleevents`/`launchd` `mach-lookup`), plus launch-environment secret-name enforcement (see below). Preflight runs off the event loop via `asyncio.to_thread`. Strict `_ENV_ALLOWLIST` + pause file + declared `agent.env`, `start_new_session=True` process-group termination, concurrent Pause Everything hook, initialize (v2 only), session/new, prompt, cancel. Permission routing below. |

### macOS launch environment & `KERN_PROCARGS2`

On macOS, any same-user program can read the **initial launch environment** (`execve` `envp`) of other non-hardened programs owned by the same user via `sysctl(CTL_KERN, KERN_PROCARGS2)` — and an outside agent or bot shell running under Seatbelt is no exception. However, `KERN_PROCARGS2` exposes only variables present when the process launched, **not** variables loaded into `os.environ` afterward from `~/.config/prometheus/env`.

Because of this kernel boundary:

- **Do not export API keys or tokens in shell profiles** (`~/.zshrc`, `~/.bash_profile`, `~/.zprofile`) or in LaunchAgent `EnvironmentVariables`. Store all provider keys and tokens in `~/.config/prometheus/env` (loaded by Prometheus after startup).
- **Enforced in code:** at daemon startup — *before* `load_env_file()` runs — Prometheus snapshots the **names** (never values) of any secret-shaped variables present in the launch environment (`security/env_scrub.record_launch_env_secrets`). On macOS, `OutsideAgentDriver.start()` and bot `bash` refuse to launch while any recorded secret-shaped launch-env names are present, naming the variables to move to `~/.config/prometheus/env`.
- `cli/launchd.render_plist` also refuses to write secret-shaped variables into LaunchAgent `EnvironmentVariables`.

### Known limit on macOS: Keychain

Keychain access is not restricted by the Seatbelt outside-agent floor; macOS's own per-item Keychain prompts are the protection for Keychain items.

### `state_dirs` trade-off: avoid sharing the owner's personal `~/.claude`

Every path in `state_dirs` is bind-mounted **read-write** inside the write floor. Listing the owner's personal config directory (for example `~/.claude`) lets a confined outside agent edit the owner's real Claude Code settings — including hooks that execute shell commands — and user-level `CLAUDE.md`, which then take effect the next time the owner runs Claude Code outside the floors.

**Recommended setup:** give each registered agent a dedicated Prometheus-managed config home outside `~/.prometheus` (for example `~/.prometheus-agents/claude-code`), pass the agent's config-directory env variable if it supports one (such as `CLAUDE_CONFIG_DIR`) alongside its auth token env variable (such as `CLAUDE_CODE_OAUTH_TOKEN`), and list only that dedicated directory in `state_dirs`. Only point `state_dirs` at your personal `~/.claude` if you explicitly accept that the confined agent can modify your personal agent settings and hooks.

### Defense in depth: why permission settings are pinned read-only

The ACP permission gate only sees what the outside agent **asks** via `session/request_permission`. An outside agent running autonomously can still attempt direct filesystem or process actions without asking — so the kernel confinement floors are the real security boundary, not the permission prompt alone.

To keep a confined agent from weakening its own tool-approval policy (for example, pre-approving tools or adding auto-run hooks), the Linux floor pins permission settings read-only inside the namespace:

- `<worktree>/.claude/` is mounted read-only as a directory (`--ro-bind` when present, or a read-only empty `--tmpfs` when absent, with empty mountpoint stubs cleaned up on close) so the agent can neither edit existing settings nor create `settings*.json` files in the worktree without leaving empty mount-point files behind.
- Inside each declared `state_dir`, existing `settings*.json` files plus `settings.json` and `settings.local.json` (when absent) are pinned read-only so edits and creates fail with `EROFS`/`EBUSY` while the rest of `state_dir` stays writable for session state.

Note: Linux bind-mount pinning operates on concrete paths rather than filename globs inside a writable `state_dir`, so any agent-specific settings filename outside `settings.json` / `settings.local.json` that does not already exist at launch is not dynamically glob-blocked; the kernel read/write floors remain the hard boundary regardless of what the agent writes inside its own `state_dir`.

### Default secret-file hiding and `.git/config` credential protection

All confined launches sharing `apply_outside_agent_floor` (outside ACP agents, bot `bash` shells, and Blackboard workers) hide untracked and git-ignored secret-named files inside writable roots by default using the single canonical list in `security/secret_files.py` (`.env`, `.env.*` excluding `.env.example`/`.env.sample`/`.env.template`, `id_rsa`, `id_ed25519`, `credentials.json`, `secrets.yaml`, `secrets.yml`, `mcp_servers.json`, `*.pem`, `*.key`, `*.p12`, `*.pfx`, `*.jks`) — shared directly with handoff `compile_brief`. Git-tracked secret-named files (detected before launch via the hardened `git ls-files -z` runner) are intentionally left unmasked because they are already readable from git history (`git show HEAD:...`) and masking them in the worktree would cause in-sandbox `git` to see them as emptied or modified:

- **Linux (`bwrap`):** At launch, Prometheus performs a bounded, no-symlink walk of each writable root (skipping `.git` and `node_modules` contents), excludes git-tracked regular files, and mounts a 0-byte `0444` empty regular file (`--ro-bind`) over every untracked/ignored match after all writable and rebind mounts so reads return empty (0 bytes, avoiding `nodev` `EACCES`) while writes fail with `EROFS`. A file the confined process creates *during* the run under one of those names on Linux stays readable to it; that is the agent's own data rather than pre-existing host secrets.
- **macOS (Seatbelt):** Prometheus emits `(deny file-read-data file-write* (require-all (subpath "<root>") (regex #"/<secret>$")))` across every writable root (including private `temp_dirs` and `rebind_writable` roots), exempts `.env.example`/`.env.sample`/`.env.template` and git-tracked regular secret files by literal path, keeps caller paths out of regex literals (safe for quotes, backslashes, and regex metacharacters), and blocks reads, overwrites, creates, `mv`, `ln`, and cross-directory moves into `$TMPDIR` while leaving `file-read-metadata` and ordinary files unaffected.
- **Boundary note:** Default secret-file hiding covers writable roots (plus `~/.config/*/*env`, `~/.prometheus`, `~/.ssh`, `~/.gnupg`, and `acp.private_paths`). Unrelated sibling directories outside the writable root are not walked at launch; list sensitive sibling paths in `acp.private_paths` (or use `strict_read_allowlist=True`, as Blackboard workers do).
- **Handoff `workspace` preview:** `POST /api/handoffs` and `GET /api/handoffs/{id}` in `isolation="workspace"` report `hidden_files_count`, `hidden_files` (sorted relative paths of untracked/ignored files that will be hidden), `hidden_files_truncated`, and `tracked_secret_files_count` / `tracked_secret_files` (listing git-tracked secret-named files with `"already in git history, visible to the agent"`).
- **`.git/config` credentials:** Across outside agents, bot `bash`, and Blackboard workers (both linked worktrees and standalone repos), URL userinfo credentials and auth-header lines (`extraheader`, `password`, `token`) in `.git/config` / `config.worktree` are stripped into a read-only replacement bind on Linux (`bwrap`) and hidden in Seatbelt on macOS while routing `git` through a read-only sanitized metadata mirror (`GIT_DIR` / `GIT_COMMON_DIR` / `GIT_WORK_TREE`) so `git` commands inside the worktree keep working without exposing embedded credentials.

## 2. Permission routing (the approval rule, applied)

An ask carries a subject (a command line, or a tool call) and the agent's
own options. The driver:

1. evaluates the subject through the gate (`evaluate`, command subjects map
   to `bash`; an unknown tool name is never assumed read-only);
2. a DENY-tier decision → the agent's `reject_once` option (or `cancelled`
   when none was offered). The agent MUST NOT proceed;
3. an ALLOW decision → the agent's `allow_once` option **directly, no
   queue** — the same call Prometheus itself would run without a prompt.
   The gate's `evaluate` writes its ALLOW audit row; the driver adds one
   naming the outside agent the allow answered (`acp-agent:<name>`), so
   the record says who ran it, not just what was allowed. The audit write
   is best-effort: a logger that cannot write never refuses a call the
   gate allowed;
4. an APPROVE decision → the **owner's approval queue**, approve-once
   (`once_only=True`, like a spawned worker's request — a driven agent's
   consent is per-call, never a lasting grant). The owner approves → the
   agent's `allow_once` option. **Never `allow_always`**, even when the
   agent offers it;
5. no gate, no `allow_once` option offered, no queue for an APPROVE, a
   timeout, a denial, or any failure along the path → refusal. Fail closed
   at every step.

The driver answers with a selection of the agent's OWN options (the
schema's contract), never an invented option id.

## 3. What this does NOT do

- No route or tool exposes the driver yet: wiring it to a surface (a
  `drive` tool, a coordinator hook) is the next slice, and each gets the
  gate's own review. This PR is the client machinery and its refusals.
- The agent-side endpoint (the `prometheus acp` shim, per-client pairing)
  is separate work; an unapproved client cannot connect there at all.
- v1 agents: initialize answers anything but v2 with a closed connection.

## 4. Tests

The far side is REAL code: the TCK's conforming v2 fixture agent
(Apache-2.0) is launched over stdio for the connection/driver round-trip
tests. Permission routing uses the real SecurityGate and ApprovalQueue:
a grant-covered ask is answered `allow_once` with NO queue entry and an
audit row naming the agent; an uncovered ask reaches the queue
approve-once; a DENY (a `denied_commands` entry) refuses even when a grant
would match it; an approval selects `allow_once` (never `allow_always`);
no gate refuses, and an APPROVE with no queue refuses while a gate ALLOW
without a queue still answers. The registry's refusals and the
machine-session hard disable are pinned, and the shipped template keeps
the registry empty and ACP off.