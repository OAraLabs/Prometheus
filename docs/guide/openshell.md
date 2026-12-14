# OpenShell sandbox

Prometheus can run inside an **OpenShell** sandbox: its own container, default-deny network egress with per-host rules, and a Landlock filesystem boundary confined to its workspace. This guide walks through setup from scratch on Linux (`amd64` and **NVIDIA DGX Spark** / `arm64`), connecting Beacon to the sandboxed daemon, troubleshooting common issues, and exactly what has been verified.

[← README](../../README.md) · [Docker](docker.md)

**Tested with OpenShell 0.1.3 on Linux `amd64`** (Ubuntu, kernel 7.0, Docker Engine 29.2.1, Docker driver), on 2026-10-11, with `packaging/openshell/smoke_openshell.py --openshell`. CI also builds and smoke-tests the sandbox image natively on **`linux/arm64`** under Docker (`container (ubuntu-24.04-arm)`). See [What was tested](#what-was-tested) and [Not tested](#not-tested).

![Beacon desktop connected to a Prometheus daemon — Mission Home Armilla, live tool timelines, offline artifacts, MCP connectors, and coding runs](../assets/shots/oara-cockpit-demo.gif)

*OAra Beacon connected to a Prometheus daemon over the same REST (`:8005`) + WebSocket (`:8010`) control plane that `openshell forward` exposes from inside the sandbox.*

---

## Prerequisites

- **Linux host with Landlock (kernel 6.2+) and Docker Engine 28+:** e.g. Ubuntu 24.04 (`amd64`) or **NVIDIA DGX Spark** running DGX OS (`arm64` / Grace Blackwell).
- **OpenShell `0.1.x` CLI and running gateway** using the Docker driver, installed per the [OpenShell documentation](https://docs.nvidia.com/openshell/).
- **A model server** — either running locally on the host (**Ollama** on `:11434`, **llama.cpp** on `:8080`, or **vLLM / NIM** on `:8000`) or a cloud API key for a provider listed in `policy.yaml`.
- **This repository cloned locally** (for `packaging/openshell/Dockerfile` and `packaging/openshell/policy.yaml`):
  ```bash
  git clone https://github.com/OAraLabs/Prometheus.git && cd Prometheus
  ```

---

## Step 1 — Verify your host model server

Inside an OpenShell sandbox, the host machine is reached at **`host.openshell.internal`** — never `localhost`.

Because traffic comes across the container bridge, your local inference server must listen on a non-loopback address (keep it firewalled from untrusted networks):

- **Ollama (`:11434`):** ensure `OLLAMA_HOST=0.0.0.0:11434` is set in your Ollama service environment, then verify:
  ```bash
  curl -sf http://127.0.0.1:11434/api/tags | head -c 200
  ```
- **llama.cpp (`:8080`):** launch `llama-server` with `--host 0.0.0.0 --port 8080`, then verify:
  ```bash
  curl -sf http://127.0.0.1:8080/v1/models | head -c 200
  ```
- **vLLM / NIM (`:8000`, common on DGX Spark):** launch with `--host 0.0.0.0 --port 8000`, then add port `8000` to `policy.yaml` in Step 3 below.

*(Using only a cloud API key? Skip to Step 2 and pass your key with `--env` in Step 4.)*

---

## Step 2 — Build the sandbox image

[`packaging/openshell/Dockerfile`](../../packaging/openshell/Dockerfile) is a thin layer on top of the published multi-arch (`linux/amd64` + `linux/arm64`) official image `ghcr.io/oaralabs/prometheus:latest`. It adds:

- `/sandbox` owned by the image's non-root user (`10001:10001`) and set as `HOME` / `WORKDIR`, so config, memory, SQLite state, logs, and the minted API token all live inside the single writable directory;
- `iproute2` for OpenShell's network namespace isolation.

```bash
docker build -f packaging/openshell/Dockerfile -t prometheus-sandbox .
```

To build completely from source (without pulling `ghcr.io/oaralabs/prometheus:latest`), build the base image first and pass it in:

```bash
docker build -t prometheus .
docker build -f packaging/openshell/Dockerfile --build-arg BASE_IMAGE=prometheus -t prometheus-sandbox .
```

---

## Step 3 — Review and trim the policy

[`packaging/openshell/policy.yaml`](../../packaging/openshell/policy.yaml) is **default-deny**: every outbound connection not listed is blocked.

| Rule | Hosts |
|---|---|
| `model_server_on_host` | `host.openshell.internal:11434` (Ollama) and `:8080` (llama.cpp) on the host running OpenShell |
| `model_providers` | Cloud providers Prometheus ships presets for: Anthropic, OpenAI, OpenRouter, Gemini, xAI, DeepSeek, Kimi, GLM, MiMo, Qwen |
| `telegram` | `api.telegram.org` |
| `slack` | `slack.com`, `wss-primary.slack.com`, `wss-backup.slack.com` |
| `discord` | `discord.com`, `gateway.discord.gg`, `*.discord.gg`, `cdn.discordapp.com` |

**Trim what you don't use:** delete `model_providers` if you run strictly local models, and delete any chat gateway you have not configured.

**Serving vLLM or NIM on port `8000`?** Add one line under `model_server_on_host.endpoints` in `packaging/openshell/policy.yaml`:

```yaml
      - { host: host.openshell.internal, port: 8000, protocol: rest, enforcement: enforce, access: read-write }   # vLLM / NIM
```

**Why every rule names `/usr/local/bin/python3.12`:** OpenShell matches the real executable path reported by the kernel, and `/opt/prometheus/bin/python` is a symlink to `/usr/local/bin/python3.12`. Other binaries inside the sandbox (such as `curl`) cannot reach even allowlisted hosts. Network rules reload live with `openshell policy set`; filesystem changes (`/sandbox`, `/tmp`) require creating a new sandbox.

---

## Step 4 — Create and start the sandbox

### Option A — Local Ollama on the host (`:11434`)

```bash
openshell sandbox create --name prometheus --from prometheus-sandbox \
  --policy packaging/openshell/policy.yaml --restart-policy on-failure -- /bin/sh -c \
  'test -f "$HOME/.prometheus/prometheus.yaml" || oara setup --noninteractive --probe-url http://host.openshell.internal:11434; exec oara daemon'
```

### Option B — Local llama.cpp (`:8080`) or vLLM / NIM (`:8000`)

Replace the `--probe-url` value with `http://host.openshell.internal:8080` (llama.cpp) or `http://host.openshell.internal:8000/v1` (vLLM / NIM, after adding port `8000` to `policy.yaml`). You can also override an existing config with `--env PROMETHEUS_OLLAMA_URL=…` or `--env PROMETHEUS_LLAMA_CPP_URL=…`.

### What this start command does

OpenShell replaces the image's `ENTRYPOINT`/`CMD` with the command after `--`. On first boot it runs `oara setup --noninteractive` against your host model server and writes `/sandbox/.prometheus/prometheus.yaml`; on subsequent restarts it skips setup and starts `oara daemon` directly. `/sandbox` survives `openshell sandbox stop` and `start`, and is removed only if you delete the sandbox.

---

## Step 5 — Forward ports, verify health, and connect Beacon

Everything inside a sandbox binds to its own loopback. Forward Prometheus's REST API (`8005`) and WebSocket stream (`8010`) to the host's loopback and read the minted API token:

```bash
openshell forward start 8005 prometheus -d
openshell forward start 8010 prometheus -d
TOKEN=$(openshell sandbox exec -n prometheus -- oara token show)
echo "$TOKEN"
```

### Verify the daemon is healthy and responding

```bash
# 1. Health check (no auth required)
curl -sf http://127.0.0.1:8005/health

# 2. Authenticated status check
curl -sf -H "Authorization: Bearer $TOKEN" http://127.0.0.1:8005/api/status | python3 -m json.tool | head -n 30

# 3. End-to-end test turn through the host model server
curl -sf -X POST http://127.0.0.1:8005/api/chat \
  -H "Authorization: Bearer $TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"session_id":"openshell-smoke","message":"Reply with OK and nothing else."}'
```

### Connect OAra Beacon

- **Beacon on the same Linux box:** open Beacon → **Quick connect** → address `http://127.0.0.1:8005` + the `$TOKEN` printed above.
- **Beacon on a Mac or laptop connecting to a headless DGX Spark / Linux box:** open an SSH tunnel from your laptop to the host's forwarded loopback ports:
  ```bash
  ssh -N -L 8005:127.0.0.1:8005 -L 8010:127.0.0.1:8010 <user>@<dgx-spark-host>
  ```
  Then connect Beacon on your laptop to `http://127.0.0.1:8005` with `$TOKEN`.

To stop the forwards later:

```bash
openshell forward stop 8005 prometheus
openshell forward stop 8010 prometheus
```

---

## Notes for NVIDIA DGX Spark (`arm64` / GB10)

DGX Spark's 128 GB unified memory lets you run large local tool-calling models (Ollama, llama.cpp, or vLLM) directly on the host while keeping the agent daemon, workspace, and egress walled off inside OpenShell:

1. **Native `arm64` container image:** `ghcr.io/oaralabs/prometheus:latest` publishes a native `linux/arm64` manifest alongside `linux/amd64` (built and smoke-tested natively on `ubuntu-24.04-arm` on every Prometheus PR). No Rosetta/QEMU emulation is needed.
2. **vLLM / NIM endpoint:** If your Spark serves models on port `8000` instead of Ollama (`11434`) or llama.cpp (`8080`), add port `8000` to `model_server_on_host` in `packaging/openshell/policy.yaml` and pass `--probe-url http://host.openshell.internal:8000/v1` in Step 4.
3. **Verify on your Spark with the shipped smoke script:** Once OpenShell is running on your Spark, you can run the same end-to-end suite used on `amd64`:
   ```bash
   python3 packaging/openshell/smoke_openshell.py --openshell
   ```
   *(See [Not tested](#not-tested) below: `arm64` has been smoke-tested in CI under Docker, while live OpenShell verification on `arm64` / DGX Spark is still pending community/maintainer verification.)*

---

## Secrets

Gateway tokens and cloud provider keys can be passed with `--env NAME=value` at `openshell sandbox create` time; they then live as ordinary environment variables inside the sandbox. OpenShell also supports keeping secrets outside the sandbox and substituting placeholders on egress (providers); that path has not been tested with Prometheus yet. The Prometheus API token authenticates requests coming *in*, so it cannot be a placeholder: it is minted into `/sandbox/.config/prometheus/env`, or supplied explicitly with `--env PROMETHEUS_API_TOKEN=…`.

---

## Inside the sandbox

- **The bash floors are off by circumstance.** The AppArmor read floor and the bubblewrap write floor cannot run inside a sandbox: no AppArmor profile can be loaded from inside, and bubblewrap is not in the image (OpenShell's seccomp filter refuses the user namespaces it needs). The daemon logs this at boot, and `/api/status` reports both as `dark`. OpenShell's own Landlock filesystem rules and network policy are the boundary instead. **Do not** set `security.bash_confinement: required`: it would refuse every shell command.
- **`web_fetch` and `web_search`:** `web_fetch` resolves DNS itself and connects by IP (its SSRF guard), so a hostname rule does not match it and OpenShell's default-deny policy refuses it. `web_search` is not in the default policy either.

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `oara setup` or chat turns fail with `Connection refused` to `host.openshell.internal:11434` (or `:8080` / `:8000`) | Host model server is listening only on `127.0.0.1` instead of the Docker bridge, or the port isn't in `policy.yaml`. | Bind the host server to `0.0.0.0` (e.g. `OLLAMA_HOST=0.0.0.0:11434`, firewalling external interfaces) and verify the port is listed under `model_server_on_host` in `policy.yaml`. |
| Every bash tool call is refused inside the sandbox | `security.bash_confinement: required` is enabled in `prometheus.yaml`. | Remove `required` (leave default/off inside OpenShell) — OpenShell's Landlock + egress policy is the active sandbox floor. |
| `curl` inside `openshell sandbox exec` gets blocked even to an allowed host | Expected by design: `policy.yaml` restricts egress to `/usr/local/bin/python3.12`. | Test allowlisted hosts using `/usr/local/bin/python3.12` (or Prometheus itself), not `curl`. |
| `401 Unauthorized` when connecting Beacon or calling `/api/status` | Wrong or stale token, or sandbox was deleted and re-created with a fresh minted token. | Re-read the live token with `openshell sandbox exec -n prometheus -- oara token show`. |
| `openshell forward start 8005 prometheus -d` fails (`address already in use`) | Another local Prometheus daemon or a stale forward is already bound to `:8005` / `:8010`. | Stop the old forward (`openshell forward stop 8005 prometheus`) or stop any host `oara daemon` before forwarding. |
| `web_fetch` returns a network/policy error | Default-deny policy blocks raw IP connections and unlisted web hosts. | Expected under default policy; keep `web_fetch` disabled inside strict sandboxes or run it outside OpenShell. |
| Config and memory disappeared after recreating the sandbox | `openshell sandbox delete` removes the container's `/sandbox` filesystem. | Use `openshell sandbox stop` / `start` for restarts; back up `/sandbox/.prometheus` before deleting a sandbox. |

---

## What was tested

`packaging/openshell/smoke_openshell.py --openshell` against OpenShell 0.1.3 (CLI and gateway from the release tarballs, checksums verified; plaintext loopback gateway, Docker driver), Linux `amd64`, 2026-10-11:

1. A stub model server ran on the host; the sandbox was created from the sandbox image with `policy.yaml` plus one rule for the stub's port, and the start command above.
2. `oara setup` inside the sandbox reached the stub as `host.openshell.internal`, and the daemon came up healthy.
3. `openshell forward` brought `8005` and `8010` to the host's loopback. Through them, `/health` answered, `/api/status` refused a request without the token and accepted the minted one, and both bash floors reported `dark`.
4. A REST agent turn through the forward completed a model→tool→model round trip against the model on the host.
5. Egress from the daemon's interpreter: Telegram's Bot API, Slack's `api.test`, and Discord's REST API answered over HTTPS through the sandbox's TLS inspection, and Discord's gateway WebSocket sent its HELLO. A host not in the policy (`example.com`) was refused, and so was `curl` to an allowed host.
6. The filesystem: `/sandbox` writable; `/opt/prometheus`, `/home/prometheus`, and `/etc` not.
7. `openshell sandbox stop` and `start`: the start command found the config and did not run setup again, and the API token was unchanged.

CI builds the sandbox image on both `amd64` and `arm64` and runs `packaging/openshell/smoke_openshell.py --docker`: the image under plain Docker, with the daemon's state under `/sandbox`.

## Not tested

- `arm64` / DGX Spark live inside OpenShell (CI verifies the `arm64` sandbox image under plain Docker only), macOS, WSL, and the Podman, Kubernetes, and MicroVM drivers.
- Live Telegram, Slack, and Discord bots: only that their hosts answer the daemon's interpreter. Slack's Socket Mode WebSocket needs an app token and was not opened.
- Calls to the cloud model providers: their hosts are in the policy, but none was called.
- OpenShell's credential substitution (providers and placeholders) with Prometheus.
- Beacon via `openshell service expose` (gateway URLs): tested over `openshell forward` loopback tunnels only.
- OpenShell `0.0.x`, including its `inference.local` endpoint. This guide is for `0.1.x`.
- Discovery on the local network (mDNS). Not expected to work: the sandbox's sockets bind to its own loopback.
