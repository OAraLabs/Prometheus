# Run OAra Prometheus in an OpenShell sandbox

Prometheus can run inside an [OpenShell](https://github.com/ai-openshell/openshell) sandbox: its own container, default-deny network egress with per-host rules, and a filesystem limited to its workspace. This guide takes you from a clean machine to a sandboxed Prometheus daemon that talks to a model server on the same machine and can be reached from Beacon.

[← README](../../README.md) · [Docker](docker.md)

**Status of testing.** Tested with OpenShell 0.1.3 on Linux amd64 (Ubuntu, Docker Engine 29.2.1, Docker driver) on 2026-10-11, and with OpenShell **0.1.12** on Linux `arm64` (DGX Spark GB10, Ubuntu 24.04, Docker Engine 29.6.2, Docker driver) on 2026-12-20, using `packaging/openshell/smoke_openshell.py --openshell` (8/8 passed on both). CI also builds and smoke-tests the sandbox image on both `amd64` and `arm64` under plain Docker. See [What was tested](#what-was-tested) and [Not tested](#not-tested).

---

## Overview

**What you'll accomplish**

- Install OpenShell and confirm its local gateway is running.
- Build the Prometheus sandbox image from this repository.
- Start a local model server (llama.cpp, TensorFold, Ollama, or vLLM) that the sandbox can reach.
- Create a sandbox from the Prometheus image with a default-deny policy, and let Prometheus set itself up against the model server.
- Forward the API and the WebSocket bridge to this machine, and check that the daemon answers, refuses requests without its token, and completes an agent turn.
- Verify that the policy refuses traffic it does not allow.

**What you need to know first**

- Comfort with the Linux terminal and basic Docker use.
- OpenShell replaces the image's `ENTRYPOINT` and `CMD` with its own supervisor. The command after `--` is what runs.
- Inside a sandbox, a server on the host machine is `host.openshell.internal`, never `localhost`.
- Everything inside a sandbox listens on its loopback only. You reach it with `openshell forward`.

---

## Prerequisites

### Hardware

| Platform | Architecture | Notes |
|---|---|---|
| DGX Spark (GB10) | `arm64` (`aarch64`) | Runs Prometheus alongside llama.cpp, vLLM, TensorFold, or Ollama on the same machine. Configuration tested end to end with OpenShell 0.1.12 (`smoke_openshell.py --openshell`, 8/8 passed). |
| Generic Linux PC or server | `amd64` | Configuration tested end to end with OpenShell 0.1.3. |

### Software

- **Linux** with a kernel that meets OpenShell's [kernel requirements](https://github.com/ai-openshell/openshell): Landlock ABI 3 or newer (Linux 6.2+), with `landlock` in the active LSM list, plus the seccomp features OpenShell probes at launch.
- **Docker Engine 28.0 or later**, with your user able to run `docker ps` without `sudo`.
- **git**, to clone this repository, and **curl**.
- **A model server** on the same machine, with a model loaded that supports tool calling.

Check the basics:

```bash
uname -m
docker info --format '{{.ServerVersion}}'
git --version
```

---

## Step 1. Install OpenShell

Install the CLI, the policy prover, and a local gateway with the official installer, pinning `OPENSHELL_VERSION=v0.1.12` for now:

```bash
curl -LsSf https://raw.githubusercontent.com/ai-openshell/openshell/main/install.sh | OPENSHELL_VERSION=v0.1.12 sh
```

The official repository is [`ai-openshell/openshell`](https://github.com/ai-openshell/openshell) (CNCF). Pin `OPENSHELL_VERSION=v0.1.12` on Linux for now: `v0.1.13` stopped publishing Linux `.deb`/`.rpm` packages and compute drivers in core releases (moving them to `ai-openshell/packages`), so an unpinned `install.sh` run exits on Ubuntu/Debian. `v0.1.12` publishes both `amd64` and `arm64` Debian packages (including `openshell_0.1.12-1_arm64.deb`) and standalone `aarch64`/`x86_64` tarballs.

Open a new shell so `openshell` is on your `PATH`, then check the gateway:

```bash
openshell --version
openshell status
systemctl --user status --no-pager openshell-gateway
```

On Linux the gateway runs as a systemd user service at `https://127.0.0.1:17670`. `openshell status` should report that it is connected. If the service isn't running:

```bash
systemctl --user start openshell-gateway
```

---

## Step 2. Get the Prometheus source

The sandbox image and its policy live in this repository (the release publishes the base container image, not the sandbox layer).

```bash
git clone https://github.com/OAraLabs/Prometheus.git
cd Prometheus
git checkout v0.10.2   # optional: pin a specific release tag
```

---

## Step 3. Build the sandbox image

[`packaging/openshell/Dockerfile`](../../packaging/openshell/Dockerfile) adds what a sandbox needs on top of the official image:

- `/sandbox` as the workspace, owned by the image's non-root user (`10001:10001`) and set as `HOME`, so the config, memory, logs, and the API token all live in the one writable place;
- `iproute2`;
- `ENV PROMETHEUS_NONDUMPABLE=0`, which disables Linux `prctl(PR_SET_DUMPABLE, 0)` on the daemon process (see [Inside the sandbox](#inside-the-sandbox) for why OpenShell 0.1.12 needs this).

The official base image `ghcr.io/oaralabs/prometheus` is published for both `linux/amd64` and `linux/arm64`, so this works directly:

```bash
docker build -f packaging/openshell/Dockerfile -t prometheus-sandbox .
```

To pin a specific release tag instead of `latest`, pass `--build-arg BASE_IMAGE=ghcr.io/oaralabs/prometheus:0.10.2`. To build completely from source on a local image:

```bash
docker build -t prometheus .
docker build -f packaging/openshell/Dockerfile --build-arg BASE_IMAGE=prometheus -t prometheus-sandbox .
```

---

## Step 4. Start a local model server

Run one model server on the host. The sandbox reaches it as `host.openshell.internal:<port>`.

| Server | Default port | In the shipped policy? |
|---|---|---|
| Ollama | `11434` | Yes, `host.openshell.internal:11434` |
| llama.cpp (`llama-server`) | `8080` | Yes, `host.openshell.internal:8080` |
| TensorFold | `8080` | Yes, same port as llama.cpp |
| vLLM | `8000` | **No.** Add a rule for port `8000` (see Step 5) |

Check it from the host:

```bash
curl -s http://localhost:11434/api/tags    # Ollama
curl -s http://localhost:8080/v1/models    # llama.cpp or TensorFold
curl -s http://localhost:8000/v1/models    # vLLM
```

**Binding.** A model server bound strictly to `127.0.0.1` may not be reachable across the container bridge from inside a sandbox. If `oara setup` cannot reach `host.openshell.internal:<port>`, bind the model server to `0.0.0.0` (e.g. `OLLAMA_HOST=0.0.0.0:11434` or `--host 0.0.0.0`) and keep that port blocked from untrusted networks with your host or network firewall.

---

## Step 5. Review the policy

[`packaging/openshell/policy.yaml`](../../packaging/openshell/policy.yaml) denies everything it does not list. It allows:

| Rule | Hosts |
|---|---|
| `model_server_on_host` | `host.openshell.internal:11434` (Ollama) and `:8080` (llama.cpp, TensorFold) |
| `model_providers` | Cloud providers Prometheus ships presets for: Anthropic, OpenAI, OpenRouter, Gemini, xAI, DeepSeek, Kimi, GLM, MiMo, Qwen, Hugging Face |
| `telegram` | `api.telegram.org` |
| `slack` | `slack.com`, and the Socket Mode WebSocket hosts `wss-primary.slack.com` and `wss-backup.slack.com` |
| `discord` | `discord.com`, the gateway WebSocket (`gateway.discord.gg`, `*.discord.gg`), and `cdn.discordapp.com` |

Delete the rules you don't use.

Every rule names one binary: the image's interpreter, `/usr/local/bin/python3.12`, by its real path, because OpenShell matches the executable the kernel reports and `/opt/prometheus/bin/python` is a symlink to it. Other binaries in the sandbox, such as `curl`, reach nothing.

The filesystem section makes `/sandbox` and `/tmp` writable and the rest read-only. Network rules reload live with `openshell policy set`. Filesystem changes need a new sandbox.

**For vLLM on port `8000`**, add this endpoint under `model_server_on_host` in a copy of the policy:

```yaml
      - { host: host.openshell.internal, port: 8000, protocol: rest, enforcement: enforce, access: read-write }   # vLLM
```

**For a strictly local-only setup**, remove `model_providers`, `telegram`, `slack`, and `discord` so the agent can reach only your local model server:

```yaml
version: 1

filesystem_policy:
  include_workdir: true
  read_only: [/bin, /usr, /lib, /etc, /proc, /dev/urandom, /var/log, /opt/prometheus]
  read_write: [/sandbox, /tmp, /dev/null]

landlock:
  compatibility: best_effort

network_policies:
  model_server_on_host:
    name: model-server-on-host
    endpoints:
      - { host: host.openshell.internal, port: 11434, protocol: rest, enforcement: enforce, access: read-write }   # Ollama
      - { host: host.openshell.internal, port: 8080, protocol: rest, enforcement: enforce, access: read-write }    # llama.cpp / TensorFold
      - { host: host.openshell.internal, port: 8000, protocol: rest, enforcement: enforce, access: read-write }    # vLLM (optional)
    binaries:
      - path: /usr/local/bin/python3.12
```

---

## Step 6. Create the sandbox

```bash
openshell sandbox create --name prometheus --from prometheus-sandbox \
  --policy packaging/openshell/policy.yaml --restart-policy on-failure --detach -- /bin/sh -c \
  'test -f "$HOME/.prometheus/prometheus.yaml" || oara setup --noninteractive --probe-url http://host.openshell.internal:11434; exec oara daemon'
```

- Change `--probe-url` to match your server: `:8080` for llama.cpp or TensorFold, `:8000` for vLLM (with the port `8000` rule from Step 5). `--probe-url` probes that URL for both an OpenAI-compatible server (`/v1/models`) and Ollama (`/api/tags`).
- The start command runs `oara setup` only on first boot; restarts keep the existing config.
- `--detach` returns to your shell instead of attaching to the daemon's output.
- `--restart-policy on-failure` restarts the daemon after a nonzero exit.
- `/sandbox` lives in the sandbox's container: it survives `openshell sandbox stop` and `start`, and is removed only when you delete the sandbox.

Check that it is running:

```bash
openshell sandbox list
openshell sandbox get prometheus
openshell logs prometheus --since 10m
```

---

## Step 7. Reach it

Forward the REST API (`8005`) and the WebSocket bridge Beacon streams from (`8010`) to this machine's loopback:

```bash
openshell forward start 8005 prometheus -d
openshell forward start 8010 prometheus -d
openshell forward list
openshell sandbox exec -n prometheus -- oara token show
```

Connect Beacon on this machine to `http://127.0.0.1:8005` with that token, or call the API with `Authorization: Bearer <token>`. Stop the forwards with `openshell forward stop 8005 prometheus` (and `8010`).

**Beacon on another device (LAN / tailnet via `openshell service expose`).** `openshell forward` binds only the host's loopback. To reach Prometheus from another device on your local network or tailnet, expose both ports through the OpenShell gateway with `--authorization-mode bearer-passthrough`:

```bash
openshell service expose prometheus 8005 api --authorization-mode bearer-passthrough
openshell service expose prometheus 8010 ws --authorization-mode bearer-passthrough
```

- **REST (`8005`):** OpenShell forwards `Authorization: Bearer <token>` unchanged (default `strip` mode removes it) and validates only `Bearer` header syntax when present (returning `400` on non-Bearer or empty `Authorization` headers; missing `Authorization` passes through so Prometheus answers `401`).
- **WebSocket (`8010`):** Prometheus authenticates WebSockets with a first-frame `{"type": "auth", "token": ...}` message rather than a handshake header. Under `bearer-passthrough`, the WebSocket upgrade succeeds with **no `Authorization` header**, forwards `Origin` so Prometheus enforces `web.cors` (`4403` on disallowed origins), closes invalid/missing first-frame auth with `4401`, and stays open across long idle periods (verified with a 15-minute idle hold, both silent and with keepalive pings, plus drop/reconnect recovery).
- **Beacon setup:** Because `openshell service expose` assigns REST and WebSocket **two distinct hostnames on the same gateway port** (instead of `:8005` and `:8010` on one host), enter both the REST URL and the explicit WebSocket URL in Beacon rather than letting Beacon derive `:8010` from the REST host. Keep the exposed gateway scoped to your private LAN or tailnet — never the open internet.

---

## Step 8. Verify

1. **The API is up:**

   ```bash
   curl -s http://127.0.0.1:8005/health
   ```

2. **The token is enforced:**

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:8005/api/status          # expect 401
   TOKEN=$(openshell sandbox exec -n prometheus -- oara token show | head -1)
   curl -s -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8005/api/status        # expect 200
   ```

3. **An agent turn reaches the model on the host:**

   ```bash
   curl -s -X POST http://127.0.0.1:8005/api/chat \
     -H "Authorization: Bearer $TOKEN" -H 'Content-Type: application/json' \
     -d '{"session_id": "openshell-check", "content": "Reply with the word ready."}'
   ```

   The reply returns JSON with a `text` field.

4. **The policy blocks what it does not allow.** From the daemon's own interpreter, an unlisted host is refused, and `curl` is refused even for an allowlisted host:

   ```bash
   openshell sandbox exec -n prometheus -- /opt/prometheus/bin/python -c \
     "import urllib.request; urllib.request.urlopen('https://example.com', timeout=10)"
   openshell sandbox exec -n prometheus -- curl -sS -m 10 https://api.telegram.org
   openshell logs prometheus --since 5m --source sandbox
   ```

   The sandbox log records denied connections with the destination, binary, and reason.

5. **Run the full automated check** (on a Linux host with the gateway running):

   ```bash
   python packaging/openshell/smoke_openshell.py --openshell prometheus-sandbox --gateway <gateway-name>
   ```

   It starts a stub model server, creates a sandbox, verifies setup, health, token enforcement, an agent turn, egress rules, filesystem confinement, and stop/start persistence, then cleans up what it created.

---

## Secrets

Gateway tokens and provider keys can be passed with `--env NAME=value` at create time; they then live as ordinary environment variables inside the sandbox, readable by anything running as the sandbox user (including `/proc/<pid>/environ`).

The better path on OpenShell 0.1.12 is `--provider`: the sandbox only ever sees an `openshell:resolve:env:…` placeholder, and OpenShell swaps the real value in on the way out, only for the endpoints and request location the provider's profile names.

1. Keep the real values in your shell on the host, never in the sandbox. For Telegram, Prometheus reads **`PROMETHEUS_TELEGRAM_TOKEN`** (not `TELEGRAM_BOT_TOKEN`), and `gateway.telegram_token` must stay `""` in `prometheus.yaml` so the variable is what it uses:

   ```bash
   export PROMETHEUS_TELEGRAM_TOKEN=…
   ```

   Model keys use the variable your provider entry names (`api_key_env`), e.g. `OPENAI_API_KEY` or `ANTHROPIC_API_KEY`.

2. Import a provider profile for each. OpenShell 0.1.12 ships no profiles in its binaries, and its upstream examples allow only `curl`, so each profile must list the daemon's interpreter, `/usr/local/bin/python3.12`, under `binaries`. There is no upstream Telegram example; these are the fields that matter:

   | | Model key | Telegram bot token |
   |---|---|---|
   | `env_vars` | `[OPENAI_API_KEY]` (or your key's name) | `[PROMETHEUS_TELEGRAM_TOKEN]` |
   | `auth_style` | `bearer` (`header_name: authorization`) | `path_subtree`, `path_template: "/bot{credential}"` |
   | `endpoints` | the provider's API host, `protocol: rest`, `enforcement: enforce` | `api.telegram.org:443`, `protocol: rest`, `enforcement: enforce` |
   | `binaries` | `[/usr/local/bin/python3.12]` | `[/usr/local/bin/python3.12]` |

   ```bash
   openshell provider profile lint -f telegram-profile.yaml
   openshell provider profile import -f telegram-profile.yaml --global
   ```

3. Create a provider from each profile while the variable is exported (see `openshell provider --help`), and attach them when you create the sandbox with `--provider <name>`, once per provider.

**Telegram file downloads don't work through `--provider` on 0.1.12.** Bot API calls (`/bot<token>/…`: messages, `getUpdates`) are substituted, but attachments are fetched from `/file/bot<token>/…`, which a `path_template` of `/bot{credential}` does not match, so OpenShell refuses them (`403 credential_placement_mismatch`). If your bot needs to receive files, pass `PROMETHEUS_TELEGRAM_TOKEN` with `--env` instead.

This was tested on 0.1.12 (`arm64`, Docker driver) with stand-in credentials against local echo servers: the sandbox held only placeholders (no real value in its environment, `/proc/self/environ` or files), the real value reached the server only on the matching endpoint and location, and a placeholder sent to the wrong endpoint or header was refused with `403`.

The API token authenticates requests coming *in*, so it cannot be a placeholder. It is minted into `/sandbox/.config/prometheus/env`, or supplied with `--env PROMETHEUS_API_TOKEN=…`.

---

## Inside the sandbox

- **The bash floors are off by circumstance.** The AppArmor read floor and the bubblewrap write floor cannot run inside a sandbox: no AppArmor profile can be loaded from inside, and bubblewrap is not in the image (OpenShell's seccomp filter refuses the user namespaces it needs). The daemon logs this at boot, and `/api/status` reports both as `dark`. OpenShell's own Landlock filesystem rules and network policy are the boundary instead. Don't set `security.bash_confinement: required`: it would refuse every shell command.
- **Process non-dumpable hardening is off in the sandbox image (`PROMETHEUS_NONDUMPABLE=0`).** OpenShell 0.1.12's seccomp-unotify network broker (`openshell-sandbox`) inspects `connect(2)` targets via `process_vm_readv` and falls back to `/proc/<tid>/mem`. In our Docker-driver runs `process_vm_readv` returned `EPERM` (observed; the cause is not confirmed), so the broker used the fallback. When the daemon calls `prctl(PR_SET_DUMPABLE, 0)`, `/proc/<tid>/mem` becomes root-owned (`EACCES`) for the same-UID broker and every daemon `connect(2)` is refused. The sandbox `Dockerfile` therefore sets `ENV PROMETHEUS_NONDUMPABLE=0` (logged at boot and reported in `/api/status` under `runtime.nondumpable_state`). Little is lost inside the sandbox: the shell already runs as the same user in writable `/sandbox` and can read `/sandbox/.config/prometheus/env` (and `/proc/<pid>/environ`, which is why OpenShell `--provider` is preferable to `--env` for upstream API keys), while OpenShell's Landlock and egress network policy remain the boundary.
- **`web_fetch` fails closed under OpenShell 0.1.12 Policy DNS.** On 0.1.12, Policy DNS resolves every hostname inside the sandbox to a synthetic RFC 2544 address in `198.18.0.0/15`, which Prometheus's `url_guard` classifies as non-public and refuses (`SsrfBlocked`) before any packet leaves Python. (On 0.1.3's explicit proxy, `web_fetch` resolved real IPs and OpenShell refused the IP-pinned connect.) Keeping `web_fetch` fail-closed here is deliberate while upstream Policy-DNS guidance is pending: container-local loopback (`127.0.0.1:8005`) and `host.openshell.internal` are otherwise reachable from inside the sandbox, so `url_guard` cannot simply be turned off. `web_search` is not in the default policy either.

---

## Stop, restart, clean up

```bash
openshell sandbox stop prometheus      # keeps /sandbox
openshell sandbox start prometheus
openshell forward stop 8005 prometheus
openshell forward stop 8010 prometheus
openshell sandbox delete prometheus    # deletes /sandbox and its state
```

To back up the workspace before deleting, copy it out first:

```bash
openshell sandbox download prometheus /sandbox ./prometheus-sandbox-backup
```

---

## Troubleshooting

| Symptom | Likely cause | What to do |
|---|---|---|
| `openshell status` can't reach the gateway | The `openshell-gateway` user service isn't running | `systemctl --user status --no-pager openshell-gateway`, then `systemctl --user start openshell-gateway`. Logs: `journalctl --user -u openshell-gateway -n 50` |
| The sandbox goes to `Error` or stays in `Provisioning` | The image couldn't be found, the policy is invalid, or the kernel failed OpenShell's Landlock/seccomp checks | Check `openshell sandbox get prometheus` and `openshell logs prometheus`. Make sure `prometheus-sandbox` was built with the same container engine the gateway uses |
| `oara setup` finds no server and writes no config | `--probe-url` is wrong, the port isn't in the policy, or the model server is bound only to `127.0.0.1` | Verify the URL uses `host.openshell.internal` and the right port, confirm the port is under `model_server_on_host`, check `openshell logs prometheus --source sandbox` for denied connections, and see the binding note in Step 4 |
| vLLM on port `8000` is refused | The shipped policy lists only `11434` and `8080` | Add the port `8000` endpoint (Step 5) and recreate the sandbox, or reload live with `openshell policy set prometheus --policy <file> --wait` |
| `curl` from inside the sandbox fails to an allowed host | Expected: rules name only `/usr/local/bin/python3.12` | Use `/opt/prometheus/bin/python` for checks from inside |
| `curl http://127.0.0.1:8005/health` fails on the host | The forward isn't running | Check `openshell forward list`; restart with `openshell forward start 8005 prometheus -d` |
| `/api/status` shows the bash floors as `dark` | Expected inside a sandbox | Nothing to do. Don't set `security.bash_confinement: required` |
| `web_fetch` fails | Expected: on 0.1.12 Policy DNS returns synthetic `198.18.0.0/15` IPs that `url_guard` refuses (deliberate fail-closed); on 0.1.3 hostname rules reject IP-pinned connects | Leave it unused inside a strict sandbox |
| Beacon on another device or phone can't connect | `openshell forward` binds loopback only, or Beacon guessed `:8010` on the REST service hostname | Expose both `8005` and `8010` with `openshell service expose ... --authorization-mode bearer-passthrough` and enter the exposed WebSocket URL explicitly in Beacon (Step 7) |

---

## What was tested

`packaging/openshell/smoke_openshell.py --openshell` against OpenShell 0.1.3 (CLI and gateway from the release tarballs, checksums verified; plaintext loopback gateway, Docker driver), Linux `amd64`, 2026-10-11:

1. A stub model server ran on the host. The sandbox was created from the sandbox image with `policy.yaml` plus one rule for the stub's port, and the start command above.
2. `oara setup` inside the sandbox reached the stub as `host.openshell.internal`, and the daemon came up healthy.
3. `openshell forward` brought `8005` and `8010` to the host's loopback. Through them, `/health` answered, `/api/status` refused a request without the token and accepted the minted one, and both bash floors reported `dark`.
4. A REST agent turn through the forward completed a model→tool→model round trip against the model on the host.
5. Egress from the daemon's interpreter: Telegram's Bot API, Slack's `api.test`, and Discord's REST API answered over HTTPS through the sandbox's TLS inspection, and Discord's gateway WebSocket sent its HELLO. A host not in the policy (`example.com`) was refused, and so was `curl` to an allowed host.
6. The filesystem: `/sandbox` writable; `/opt/prometheus`, `/home/prometheus`, and `/etc` not.
7. `openshell sandbox stop` and `start`: the start command found the config and did not run setup again, and the API token was unchanged.

`packaging/openshell/smoke_openshell.py --openshell` was also run against OpenShell **0.1.12** (official `aarch64` release tarballs, checksums verified; Docker driver, Docker Engine 29.6.2), Linux `arm64` (DGX Spark GB10, Ubuntu 24.04), 2026-12-20 — **8/8 checks passed** with the stock sandbox image (`ENV PROMETHEUS_NONDUMPABLE=0`). Remote access via `openshell service expose ... --authorization-mode bearer-passthrough` (REST `8005` and WebSocket `8010`) was verified from a second device on the private local network, including first-frame WebSocket auth with no upgrade `Authorization` header, `Origin`/`web.cors` enforcement, a 15-minute idle WebSocket hold (both silent and with keepalive pings), and link drop/reconnect recovery.

CI builds the sandbox image on both `amd64` and `arm64` and runs `packaging/openshell/smoke_openshell.py --docker`: the image under plain Docker, with the daemon's state under `/sandbox`.

## Not tested

- **OpenShell 0.1.13+** (`v0.1.13` moved Linux packages and compute drivers out of core releases).
- **Real model servers inside OpenShell:** the automated runs used a stub; llama.cpp, TensorFold, Ollama, and vLLM have not been run through this guide end to end.
- **The trimmed local-only policy snippet on its own:** assembled from the shipped `policy.yaml`.
- macOS, WSL, and the Podman, Kubernetes, and MicroVM drivers.
- Live Telegram, Slack, and Discord bots: only that their hosts answer the daemon's interpreter. Slack's Socket Mode WebSocket needs an app token and was not opened.
- Calls to the cloud model providers: their hosts are in the policy, but none was called.
- `--provider` against the real Telegram and model provider APIs: tested only with stand-in credentials against local echo servers (see [Secrets](#secrets)).
- Full Beacon desktop/iOS UI pairing end to end over `openshell service expose` with gateway TLS + wildcard DNS (REST/WS wire protocol verified from a second device).
- Discovery on the local network (mDNS). Not expected to work: the sandbox's sockets bind to its loopback.
