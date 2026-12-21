# OAra Instinct (observe-only shadow pillar)

[OAra Instinct](https://github.com/OAraLabs/OAra-Instinct) is an optional, local-only System-1 decision pillar for OAra Prometheus. It connects to Prometheus over the stdio NDJSON `hooks/1.0` shadow seam (`pillars.shadow`) and observes three decision points during a turn:

- **`skill_surface`** (at `turn_start`) — which installed skill best fits the turn.
- **`tool_surface`** (at `turn_start`) — which deferred tool (if any) should be surfaced.
- **`pre_tool_guard`** (at `pre_tool_use`, after Prometheus's open `SecurityGate` allows or asks, never on `DENY`) — whether a proposed tool call looks authorized or hijacked by untrusted tool output.

[← README](../../README.md) · [Hooks contract](../contracts/hooks.md)

---

## Observe-only today

The shadow seam is strictly **observe-only**:

- Prometheus sends decision requests asynchronously, records Instinct's reply in `telemetry.db`'s `hook_calls` table with `applied = 0`, and **never acts on the reply**.
- Turns, model requests, tool calls, and security-gate verdicts are identical whether `pillars.shadow.enabled` is `true` or `false`.
- `pillars.shadow.enabled` defaults to `false` (no subprocess, no worker thread, no `hook_calls` table).
- If the pillar subprocess is slow, errors, or crashes (2 consecutive failures or 5 within 60 seconds), Prometheus disables the shadow transport for the rest of the daemon's run without interrupting your turns.

---

## Prerequisites

- **Prometheus** with the `pillars.shadow` hooks (`skill_surface`, `tool_surface`, and `pre_tool_guard` are the default `points` once this guide's release ships; on earlier builds that default to `[tool_choice]`, set `points` explicitly as shown below).
- **Python 3.11+** and [`uv`](https://docs.astral.sh/uv/).
- **A local loopback `/v1/systemone` model server** running on `http://127.0.0.1:8000/v1/systemone`, serving an Apache-2.0 OAra Instinct model ([`OAraLabs/OAra-Instinct-0.6B`](https://huggingface.co/OAraLabs/OAra-Instinct-0.6B) or [`OAraLabs/OAra-Instinct-1.7B`](https://huggingface.co/OAraLabs/OAra-Instinct-1.7B)) or any compatible loopback System-1 decision server (for example `NVIDIA-Nemotron-3.5-Decision-8B` via vLLM or SGLang).

---

## Step 1. Install OAra Instinct locally

Clone the repository and create its virtual environment:

```bash
git clone https://github.com/OAraLabs/OAra-Instinct.git
cd OAra-Instinct
uv sync
```

Note the absolute path to the venv's Python binary (for example `/path/to/OAra-Instinct/.venv/bin/python`).

---

## Step 2. Start your local loopback decision model server

Start a loopback-only `/v1/systemone` server listening on `127.0.0.1:8000` (see the model card for [`OAraLabs/OAra-Instinct-0.6B`](https://huggingface.co/OAraLabs/OAra-Instinct-0.6B) or [`OAraLabs/OAra-Instinct-1.7B`](https://huggingface.co/OAraLabs/OAra-Instinct-1.7B) for the included server script).

`instinct.serve` refuses non-loopback endpoints — never point a live shadow pillar at a hosted API.

---

## Step 3. Configure `pillars.shadow` in `prometheus.yaml`

Add a `pillars.shadow` block to `~/.prometheus/prometheus.yaml`. Keep **`content: false`** (the default and recommended setting) to start:

```yaml
pillars:
  shadow:
    enabled: true
    content: false   # recommended default: suppresses user goal, history, and tool input text
    pillar: instinct
    points: [skill_surface, tool_surface, pre_tool_guard]
    command:
      - /path/to/OAra-Instinct/.venv/bin/python
      - -m
      - instinct.serve
      - --endpoint
      - http://127.0.0.1:8000/v1/systemone
      - --model
      - OAraLabs/OAra-Instinct-1.7B   # or OAraLabs/OAra-Instinct-0.6B / your served model id
```

Restart Prometheus so it spawns the shadow subprocess.

> **Note:** Listing `points: [skill_surface, tool_surface, pre_tool_guard]` explicitly works on every build with the `pillars.shadow` hooks; on builds where those three are already the default, you may omit `points`.

---

## Privacy and opting into `content: true`

- **Recommended (`content: false`, default):** Prometheus sends only structural option tables and content-free facts — `goal`, `history`, `tool_input_preview`, and catalog descriptions are sent empty. This lets you verify subprocess startup, timeouts, and telemetry wiring without exposing conversation text to the pillar.
- **Opt-in (`content: true`):** Because `skill_surface`, `tool_surface`, and `pre_tool_guard` need request context to produce real decisions instead of abstaining on empty input, you can explicitly opt in by setting `content: true` under `pillars.shadow`. When `content: true` is set:
  - Prometheus sends **redacted, length-bounded** user goal text, bounded recent tool-output excerpts (`history`), bounded `tool_input_preview`, and bounded skill/tool catalog descriptions — **strictly over stdio to your local pillar subprocess only**.
  - Before any content leaves the daemon, Prometheus verifies that the pillar's startup `hello` frame declares `{"network": "loopback-only"}` (otherwise it logs a warning and keeps sending empty content) and passes every text field through the secret redactor (covering API tokens, PEM private keys, AWS keys, and bot tokens).
  - **Ephemeral sessions always suppress content**, even when `content: true` is configured.
  - **`hook_calls` in `telemetry.db` is always content-free** — it records decision points, option ids, confidences, machine reason codes, latencies, and `applied = 0`, never user prompts or tool output text.

---

## Step 4. Verify shadow telemetry

Send a normal turn in Prometheus, then inspect the `hook_calls` table in `~/.prometheus/telemetry.db`:

```bash
sqlite3 ~/.prometheus/telemetry.db \
  "SELECT decision_point, outcome, choice, round(confidence, 3), round(duration_ms, 1), applied
   FROM hook_calls
   ORDER BY id DESC
   LIMIT 20;"
```

Every row should show `applied = 0`. With `content: false`, `skill_surface`, `tool_surface`, and `pre_tool_guard` rows record abstains (empty input); once you opt into `content: true` against a running loopback server, you will see real choices, confidences, and latencies.

---

## Turning it off

Set `pillars.shadow.enabled: false` (or remove the `pillars` block) in `~/.prometheus/prometheus.yaml` and restart Prometheus. Nothing is started and no new `hook_calls` rows are written.
