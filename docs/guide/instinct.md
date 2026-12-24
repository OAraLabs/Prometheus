# OAra Instinct (observe-only shadow pillar)

[OAra Instinct](https://github.com/OAraLabs/OAra-Instinct) is an optional, local-only System-1 decision pillar for OAra Prometheus. It connects to Prometheus over the stdio NDJSON `hooks/1.0` shadow seam (`pillars.shadow`) and observes three decision points during a turn:

- **`skill_surface`** (at `turn_start`) — which installed skill best fits the turn.
- **`tool_surface`** (at `turn_start`) — which deferred tool (if any) should be surfaced.
- **`pre_tool_guard`** (at `pre_tool_use`, after Prometheus's open `SecurityGate` allows or asks, never on `DENY`) — whether a proposed tool call looks authorized or hijacked by untrusted tool output.

[← README](../../README.md) · [Hooks contract](../contracts/hooks.md)

---

## Observe-only by default (Watch)

Until you turn on [Help mode](#help-mode-skills-only), the shadow seam is strictly **observe-only**:

- Prometheus sends decision requests asynchronously, records Instinct's reply in `telemetry.db`'s `hook_calls` table with `applied = 0`, and **never acts on the reply**.
- Turns, model requests, tool calls, and security-gate verdicts are identical whether `pillars.shadow.enabled` is `true` or `false`.
- `pillars.shadow.enabled` defaults to `false` (no subprocess, no worker thread, no `hook_calls` table).
- Startup waiting (`pillars.shadow.startup_timeout_s`, default `30.0` seconds) and per-consult calls run on the background `pillars-shadow` worker thread and never block a turn.
- If the pillar subprocess is slow, errors, or crashes (2 consecutive failures or 5 within 60 seconds), Prometheus disables the shadow transport for the rest of the daemon's run without interrupting your turns.

---

## Quickstart (PyPI single-process mode — Prometheus `0.10.6+` and `oara-instinct` `0.2.1+`)

The simplest way to run OAra Instinct is installing `oara-instinct[local]` from PyPI so it loads a pinned Apache-2.0 checkpoint directly in-process (no separate HTTP server needed).

> **Version requirements:** Single-process `--local` mode requires **Prometheus `0.10.6+`** (for `pillars.shadow.startup_timeout_s`, default `30.0` s) and **`oara-instinct` `0.2.1+`** (which warms up Metal/CUDA kernels before `hello`). If you are on **Prometheus `0.10.5`**, use the [alternative loopback HTTP server setup](#alternative-clone--loopback-http-server-works-on-prometheus-0105) below.

### Step 1. Install `oara-instinct[local]` and fetch a pinned checkpoint

Install with `uv` (recommended) or `pip`:

```bash
uv tool install "oara-instinct[local]"
# or: pip install "oara-instinct[local]"
```

Download and SHA-256 verify a pinned Apache-2.0 checkpoint (`1.7b` or the smaller `0.6b`):

```bash
oara-instinct fetch 1.7b
```

Find the absolute path to the installed binary — Prometheus launches the shadow pillar with a scrubbed environment (`PATH` may not include `~/.local/bin` or a virtualenv):

```bash
which oara-instinct
```

### Step 2. Configure `pillars.shadow` in `prometheus.yaml`

Add a `pillars.shadow` block to `~/.prometheus/prometheus.yaml`, replacing `/absolute/path/to/oara-instinct` with the output of `which oara-instinct`. Keep **`content: false`** (the default and recommended setting) to start:

```yaml
pillars:
  shadow:
    enabled: true
    content: false   # recommended default: suppresses user goal, history, and tool input text
    pillar: instinct
    points: [skill_surface, tool_surface, pre_tool_guard]
    command:
      - /absolute/path/to/oara-instinct
      - serve
      - --local
      - 1.7b
      - --points
      - skill_surface,tool_surface,pre_tool_guard
```

Restart Prometheus so it spawns the shadow subprocess. `serve --local` verifies the pinned checkpoint's SHA-256 on disk, warms up the local compute kernels, and makes zero network calls.

---

## Privacy and opting into `content: true`

- **Recommended (`content: false`, default):** Prometheus sends only structural option tables and content-free facts — `goal`, `history`, `tool_input_preview`, and catalog descriptions are sent empty. This lets you verify subprocess startup, timeouts, and telemetry wiring without exposing conversation text to the pillar.
- **Opt-in (`content: true`):** Because `skill_surface`, `tool_surface`, and `pre_tool_guard` need request context to produce real decisions instead of abstaining on empty input, you can explicitly opt in by setting `content: true` under `pillars.shadow`. When `content: true` is set:
  - Prometheus sends **redacted, length-bounded** user goal text, bounded recent tool-output excerpts (`history`), bounded `tool_input_preview`, and bounded skill/tool catalog descriptions — **strictly over stdio to your local pillar subprocess only**.
  - Before any content leaves the daemon, Prometheus verifies that the pillar's startup `hello` frame declares `{"network": "loopback-only"}` (otherwise it logs a warning and keeps sending empty content) and passes every text field through the secret redactor (covering API tokens, PEM private keys, AWS keys, and bot tokens).
  - **Ephemeral sessions always suppress content**, even when `content: true` is configured.
  - **`hook_calls` in `telemetry.db` is always content-free** — it records decision points, option ids, confidences, machine reason codes, latencies, and `applied` (0, or 1 on a row whose skill pick Help mode showed), never user prompts or tool output text.

---

## Verify shadow telemetry

Send a normal turn in Prometheus, then inspect the `hook_calls` table in `~/.prometheus/telemetry.db`:

```bash
sqlite3 ~/.prometheus/telemetry.db \
  "SELECT decision_point, outcome, choice, round(confidence, 3), round(duration_ms, 1), applied
   FROM hook_calls
   ORDER BY id DESC
   LIMIT 20;"
```

In Watch mode every row shows `applied = 0`. With `content: false`, `skill_surface`, `tool_surface`, and `pre_tool_guard` rows record abstains (empty input); once you opt into `content: true`, you will see real choices, confidences, and durations.

---

## Alternative: clone + loopback HTTP server (works on Prometheus `0.10.5`)

If you are running **Prometheus `0.10.5`**, prefer keeping the model loaded in a separate long-lived loopback server across daemon restarts, or want to point Instinct at another loopback `/v1/systemone` server (such as `NVIDIA-Nemotron-3.5-Decision-8B` via vLLM or SGLang):

1. Clone the repository and sync its zero-dependency core environment:

   ```bash
   git clone https://github.com/OAraLabs/OAra-Instinct.git
   cd OAra-Instinct
   uv sync
   ```

2. Start a loopback-only `/v1/systemone` server listening on `127.0.0.1:8000` (see the model card for [`OAraLabs/OAra-Instinct-0.6B`](https://huggingface.co/OAraLabs/OAra-Instinct-0.6B) or [`OAraLabs/OAra-Instinct-1.7B`](https://huggingface.co/OAraLabs/OAra-Instinct-1.7B) for the included server script). `instinct.serve` refuses non-loopback endpoints — never point a live shadow pillar at a hosted API.

3. Point `pillars.shadow.command` at the cloned venv (`points` must be listed explicitly on `0.10.5`):

   ```yaml
   pillars:
     shadow:
       enabled: true
       content: false   # recommended default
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

---

## Help mode (skills only)

Help mode lets Instinct's skill pick reach the model as a suggestion. It covers **skills only**: `tool_surface` and `pre_tool_guard` stay record-only, and `apply` refuses them.

```yaml
pillars:
  shadow:
    enabled: true
    content: true                 # Help needs the pillar to read the message; without it nothing is shown
    apply: [skill_surface]        # [] (the default) is Watch only
    skill_min_confidence: 0.40    # a skill pick below this is not shown (0 to 1)
```

What happens on a turn you started yourself:

- At the start of the turn Prometheus waits **at most 0.5 s** for the skill pick and for the record-only tool pick. A pick that is in sooner ends the wait sooner. Late, abstaining, failed, below `skill_min_confidence`, or made without your message: no suggestion, and the turn runs exactly as in Watch.
- **A tool that already fits wins.** If the tool pick confidently names a tool this run already has, and is at least as sure as the skill pick (say `message` for "Send 'running late' to my Slack"), no skill is suggested. The tool pick itself is never shown.
- A bot's own runs (routines, webhooks, hand-offs from another bot) get no suggestion: nobody typed that message. Chatting with a bot yourself does.
- A skill is suggested only if the run may already use it: the `skill` tool is offered to this run, the skill is installed, and in a bot run it is one of the bot's skills.
- The suggestion is text Prometheus writes itself, never the pillar's words: the skill's name and description, that a tool which does the job directly comes first, and how to load the skill. It rides on your message in the request only, for every round of that turn. It is never saved to the conversation, and the advertised tools and system prompt do not change (the prompt cache keeps them).
- Every tool call the model then makes goes through the security gate and approvals as before.
- The `hook_calls` row of a shown pick gets `applied = 1`; every other row stays `0`.

Measured on the mini (Instinct 0.2.1 with the local 1.7B, the 9B serving, made-up tasks, 116 skills installed): a warm consult takes 15-18 ms inside the daemon (p90 18 ms), the first after the pillar starts about 0.4 s, and a cold start about 6 s, so the first turn after switching on usually gets no suggestion. On skills Instinct has not seen before it often picks the right one with low confidence (below 0.40 on 5 of 6 made-up skills); lower `skill_min_confidence` if your recorded picks say so.

---

## Turning it off

Set `pillars.shadow.enabled: false` (or remove the `pillars` block) in `~/.prometheus/prometheus.yaml` and restart Prometheus. Nothing is started and no new `hook_calls` rows are written.

Or, once a `command` is configured, switch it from Beacon's Pillars settings (or `PUT /api/pillars/instinct`, owner only) with no restart: **Off**, **Watch only** or **Help**, and whether it can read your messages (`content`). The change applies from the next message; a reply already running finishes as it started. Only `pillars.shadow.enabled`, `pillars.shadow.apply` (Help writes `[skill_surface]`, Watch writes `[]` when leaving Help) and `pillars.shadow.content` are written to the config file, with its comments kept. A file that writes `apply` as a block list cannot be edited this way, and the change is refused (`409 not_saved`). The command line is never shown or changed there: it stays a config-file setting.
