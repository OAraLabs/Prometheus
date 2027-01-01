# Changelog

Notable changes in each release, newest first. Releases before 0.9.7 are described on the [GitHub releases page](https://github.com/OAraLabs/Prometheus/releases).

## Unreleased

Entries for the next release are in [changelog.d/](changelog.d/), one file per pull request (see CONTRIBUTING.md).

## 0.10.12 (2027-01-01)

### Before you upgrade

- Summaries of long chats and GEPA skill variants now go to the model your chats use. They were sent a model named
  `default`, which vLLM and the cloud APIs refuse, so there they failed. On a cloud model, summaries now use some
  tokens. GEPA still uses a hosted provider only with `learning.gepa_allow_hosted: true`. A model named in
  `context.summary_model` or `learning.gepa_model` is still used instead, so if you set one only to get summaries
  working, you can remove it.
- A connector whose server stops, restarts or refuses a call now shows `failed` and stays off until you switch it off
  and on under Connectors or restart Prometheus. Nothing reconnects by itself.
- Checking a Gemini key, in setup or when you save one, now also sends one one-token chat, so it counts against the
  key's quota. A key that is over its limit right now is reported as that, not as a bad key.
- Messages that name the variable in `api_key_env` (`oara doctor`, start-up errors, the model commands, worker starts, a
  saved machine's status, the image and video tools) now show it only when it looks like a variable name: letters,
  digits and underscores, up to 31 characters, or a name Prometheus made for a saved machine. Otherwise they say the
  value is not shown, since it may be the key itself. The key is read as before. If you see that, put the key in
  `~/.config/prometheus/env` under a variable name and set `api_key_env` to that name.
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Memory: summaries of long chats now work on vLLM and on cloud models. They were sent the model name `default`.
  vLLM refuses a name it does not serve (404), and so do the cloud APIs, so on those the summaries of long chats
  failed; llama.cpp ignores the name. Summaries now use the model your chats use. On a cloud model they now use some
  tokens, which they did not while they failed. A model named in `context.summary_model` is still used instead.
- Memory: after three failed summaries, summarising now tries again after 5 minutes. It used to stop until Prometheus
  restarted.
- Learning: GEPA skill variants were also sent the model name `default` (the template's `learning.gepa_model`), so on
  vLLM every one failed. They now use the main model; a model named in `learning.gepa_model` is still used as it is. A
  proposal records the model that wrote it.
- Pictures: when the model can't read a picture, Prometheus says so in the chat and tells the model that it has not seen
  it and must not guess. Before, the model got only a file name (`[The user sent an image: photo.png]`) and could make
  up what the photo showed, and the person was told nothing. This covers Beacon, the phone, Telegram and Discord.
- Pictures: a model known not to take pictures is no longer sent one: a llama.cpp or TensorFold server that says so, or
  `vision: false` on the model in `prometheus.yaml` (vLLM and other OpenAI-compatible servers). A model that nobody
  has said anything about is still tried.
- Slack: a message with a picture is answered, with a line that Prometheus doesn't read pictures sent in Slack. Before,
  the whole message was dropped, its text too, and an @mention was answered with no word of the picture.
- API: `POST /api/chat` accepts a list of text and picture parts. It reads no picture; the reply says so in `notices`.
  Before, a list was a server error.
- Setup: checking a Gemini key now also sends one one-token chat, after the free model list, through the address
  Prometheus sends Gemini chats to and with the default model. The key is only `ok` if that chat answers. A 429 there
  means the key is good but Google will not run a chat for it right now (a rate limit or a quota), so the check says
  so instead of calling the key bad, and saving it says the same. A key the model list refuses still spends nothing.
- Connectors: a connector whose server stops, restarts or refuses a call no longer stops the daemon. Its card reads
  `failed` with the reason, its tools answer with an error that says so, and everything else keeps running. The same
  goes for a local connector that prints something that is not text. A connector that lost its connection stays off
  until you switch it off and on under Connectors or restart Prometheus: nothing reconnects by itself.
- Connectors: a call made after a connector's server went away answers at once. It used to wait for the tool timeout
  (5 minutes) or fail with an empty message. One exception: a call already running on a streamable HTTP server when
  that server dies still waits, until the timeout or until somebody opens the connector list.
- Connectors: adding a connector or switching one on no longer drops the next request from the same app, and a local
  connector that misses its connection timeout is stopped instead of left running.
- Connectors: one that is switched off, deleted or connected again while it is still connecting stays that way, and
  keeps its `allowed_tools`.
- Connectors: the reason a connection failed no longer repeats the connector's address or a header.
- Connectors: a server that goes silent during the handshake holds up the start for its connection timeout plus 10
  seconds at most, and several that do not answer the goodbye no longer add up at shutdown.
- Security: Google's newer API keys (they start with `AQ.`) are hidden in logs, kept chats, the permission audit log,
  approval prompts, handoff briefs and error messages, as the older `AIza` keys are. The audit log also keeps no part
  of a credential that has a dot in it (a JWT, a `ya29.` token) after a label such as `token=`. A key put in
  `api_key_env` by mistake is no longer printed by `oara doctor`, start-up errors, the model commands, worker starts,
  a saved machine's status or the image and video tools.

## 0.10.11 (2026-12-31)

### Before you upgrade

- If your main model is a vLLM, LM Studio or TensorFold server (at any address) or an `openai_compatible` server at a
  home address, Prometheus now sends it a test request in the background: fixed text and one made-up tool that is never
  run, once plain and once streamed, and once more without the tool if the server refuses it. Nothing of yours is in it
  beyond the model name and the server's own key, sent as for a chat, and the cloud providers are never asked. It is
  sent after a start, up to four more times over about a quarter of an hour if the answer is missing or bad, and again
  when the server restarts or serves another model. To notice that, Prometheus reads the server's model list once a
  minute, so a restart that is over within a minute or two can go unnoticed. Such a server that a chat is routed to is
  asked the same way once a turn goes there. On LM Studio the test can load the configured model, as a chat would. `oara
  doctor` sends the same test each time it runs.
- A model that `config/model_registry.yaml` doesn't list (any fine-tune) on such a server moves from adapter tier `full`
  to `light` once the test call works: its tools go in the request and the system prompt no longer asks for JSON. To
  keep `full`, name the model in `adapter.model_tiers` (`my-finetune: full`). On vLLM, tool calls need
  `--enable-auto-tool-choice --tool-call-parser <style>`; without them the model stays on `full` and `oara doctor`
  says so.
- A local model reached by a per-chat pick, a routing rule, the cheap model, the escalation or a `router.fallback`
  entry now gets its tier the way the main model does. One the registry lists as `light`, on llama.cpp and Ollama too,
  now runs at `light` there; before, a route always ran at `full`.
- On a vLLM, LM Studio or TensorFold server that reports its context window, a reply can now use up to 16,384 tokens,
  never more than a quarter of the window, for a model Prometheus has no figure of its own for; a long conversation
  lowers it, and conversations are not summarised any sooner. Before, it was 4,096 whatever the window.
  `context.model_overrides.<model>.max_output_tokens` (or a route's `max_tokens`) sets it instead, within the same
  quarter of the window as before. Coding runs stay at 4,096 on all three, and the terminal chat and workers stay at
  4,096 on vLLM and LM Studio, unless `max_output_tokens` is set.
- A tool call cut off at the output limit is no longer run. The model is asked to send it in smaller pieces; if nothing
  makes up for it by the end of the turn, the reply says so (on the `/v1` API, with `finish_reason: length`).
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Providers: Prometheus now finds out whether tool calls work on your own vLLM, LM Studio, TensorFold or
  `openai_compatible` server by trying one with a made-up tool, in the background (a coding run or a worker
  tries before it starts; `--once` and `--route` chats don't try). A model the registry doesn't list
  (any fine-tune) then gets adapter tier `light` when the call works. Before, it always got `full`, which adds "respond
  ONLY with a JSON object" to the system prompt although the server already reads the model's own calls. It asks again
  when the server comes up late, restarts or serves another model, and a new answer is used from the next turn. The
  cloud providers and `openai_compatible` servers outside your home network are never asked. `adapter.model_tiers` and the
  registry still decide first.
- Providers: when tool calls don't work on such a server, the log says so once, and `oara doctor` says so with what to
  check (on vLLM: `--tool-call-parser`).
- Adapter: tier `light` leaves the system prompt unchanged for every model on an OpenAI-compatible server. Before, a
  model with "gemma" in its name still got a list of the tools and a JSON example. Gemma on llama.cpp and Ollama is as
  before.
- Router: a local model reached by a per-chat pick, a routing rule, the cheap model, the escalation or a
  `router.fallback` entry now gets its adapter tier the way the main model does: `adapter.model_tiers`, then the
  registry, then what its server says about tool calls, then `full`. Before, it always got `full`, also on llama.cpp and
  Ollama and for models the registry lists as `light`. A server is asked in the background when a route to it is used, so
  the first turn or two there can still run at `full`. Cloud routes are as before.
- Providers: a reply on your vLLM, LM Studio or TensorFold server can now use up to 16,384 tokens when the server reports
  its context window, for a model Prometheus has no own figure for. It was 4,096 whatever the window, so a tool call that
  writes a long file was cut off and lost. The limit is never more than a quarter of the window, a long conversation
  lowers it, and conversations are not summarised any sooner than before. Without a reported window it stays at 4,096;
  that includes coding runs, and the terminal chat and workers on vLLM and LM Studio. llama.cpp, Ollama, cloud models,
  `max_output_tokens` and a route's `max_tokens` are as before.
- Agent: when a reply is cut off at the output limit while it writes a tool call, you now see that. The turn used to end
  as if it had finished, with the model's own "done" or with half a call shown as the answer. The model is still asked to
  send the call in smaller pieces first; the note appears when nothing made up for it. A turn that ends on such a note
  answers `finish_reason: length` on the `/v1` API.
- Agent: two kinds of cut-off tool call ran with half their content, so a file could be written half and reported as
  done: calls in Qwen's XML style, and calls whose JSON the server had completed itself. They are now recognised and not
  run.

## 0.10.10 (2026-12-30)

### Before you upgrade

- A bot with `model.backend: local` now runs on Ollama, LM Studio, vLLM, TensorFold or an `openai_compatible` server
  at a home address (this computer, your home network or your tailnet), and on llama.cpp at any address, as before. On
  one of those servers at any other address, or with no known address, it is still refused; name the engine
  (`backend: vllm`) to run it there. A bot you changed to name its engine to get past the refusal in 0.10.8 or 0.10.9
  keeps working, and can go back to `local` if its server is at a home address.
- A server address written as one number (`http://134744072:8000`) or in hex is now judged by the IPv4 address it
  stands for, and 6to4, Teredo and local-use NAT64 (`64:ff9b:1::/48`) IPv6 addresses no longer count as home
  addresses. If your main model, a fallback or the video-ingest vision model is an `openai_compatible` server written
  that way at an internet address, it now counts as hosted for what Prometheus sends it, and a `local` bot is refused
  on it.
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Bots: a bot with `model.backend: local` runs when the main model is Ollama, LM Studio, vLLM, TensorFold or an
  `openai_compatible` server at a home address: this computer, your home network or your tailnet. Before, `local`
  matched llama.cpp only, so switching the main model to another of your own servers made every such bot fail with
  "refusing to run on mismatched backend". llama.cpp keeps running at any address, as before. On one of the others at
  any other address, or with no known address, a `local` bot is refused and the message says what to do: name the
  engine (`backend: vllm`) to run there. A bot that names one engine (`backend: vllm`, `backend: llama_cpp`) or one
  address (`model.base_url`) still runs only there. `local` still refuses cloud providers.
- Providers: a numeric address is judged by the address it stands for, however it is written: `http://2130706433:8000`
  is 127.0.0.1 and counts as this computer, and `http://134744072:8000` is 8.8.8.8 and does not count as a home
  address. 6to4 (`2002::/16`), Teredo (`2001::/32`) and local-use NAT64 (`64:ff9b:1::/48`) addresses are not home
  addresses. This applies everywhere Prometheus asks whether a server is at a home address: bots, the fallback, the
  system prompt, billing, idle wiki synthesis, GEPA and where video-ingest keyframes go.
- Bots: a bot with `model.backend: openai` runs on OpenAI. The live OpenAI provider calls itself `gpt`, so the check
  refused every such bot with "refusing to run on mismatched backend", while `backend: gpt` worked. Nothing else about
  which backend a bot may run on changes.

## 0.10.9 (2026-12-29)

### Before you upgrade

- If your main model or a fallback model is an `openai_compatible` server at an internet address (anything but this
  computer, a private or Tailscale address, or a local name), or one with no address, it now counts as hosted for what
  Prometheus sends it, like a cloud provider. Its system prompt gets a pointer to the `anatomy` tool instead of this
  machine's summary, with home paths written `~/…` (set `anatomy.include_in_hosted_prompt: true` to keep the
  summary); idle wiki synthesis and GEPA no longer run on it unless `sentinel.wiki_synthesis_allow_hosted` or
  `learning.gepa_allow_hosted` is `true`; and a turn that falls back to it gets every full tool schema instead of the
  short local list. 0.10.7 and 0.10.8 treated every `openai_compatible` server as local for these. Bots already went
  by the address in 0.10.8 and are unchanged.
- A llama.cpp or Ollama address that ends in `/v1`, under `backends:` or as `model.base_url`, is now asked at the
  server's root, so a machine that showed as down works without editing; a new save writes the address without
  `/v1`. A llama.cpp or Ollama served under a path that itself ends in `/v1` can no longer be named. vLLM, LM Studio,
  TensorFold and other OpenAI-compatible addresses keep their `/v1`.
- If `router.fallback` lists a hosted model, a run that moves to it after repeated tool-format errors now sends it
  the hosted prompt: a pointer to the `anatomy` tool instead of this machine's summary, with home paths written
  `~/…`, unless `anatomy.include_in_hosted_prompt` is `true`. With `learning.video_ingest` on, a vision model with no
  `base_url` whose address variable points outside your network now gets the hosted warning, at start and in
  `oara doctor`.
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Providers: for what Prometheus sends it, an `openai_compatible` server counts as local by its address: local on this
  computer, your home network or your tailnet, hosted at any other address or none. Bots, the fallback, the system
  prompt, idle wiki synthesis and GEPA share this rule, so `anatomy.include_in_hosted_prompt`,
  `sentinel.wiki_synthesis_allow_hosted` and `learning.gepa_allow_hosted` apply to a server on the internet.
  llama.cpp, Ollama, LM Studio, vLLM and TensorFold are unchanged.
- Home machines: a llama.cpp or Ollama address works with or without a trailing `/v1`. Copying the OpenAI-style address
  (`http://gpu-box:8080/v1`) used to pass the check and then show the machine as down. Both forms now name the same
  machine in the check, when it is saved, in chats and as the main model, and machines already saved with `/v1` work
  without editing. vLLM, LM Studio, TensorFold and other OpenAI-compatible servers keep their `/v1`.
- Tests: the live macOS mount-floor test tries `hdiutil create` up to three times, a short wait apart, and on failure
  shows hdiutil's own message. On a GitHub macOS runner it can fail for a moment ("Resource busy") before the test
  checks anything.
- Privacy: a run that moves to a `router.fallback` model after repeated tool-format errors shapes its system prompt
  again for that model, in both directions, and the prompt's model line names that model. A hosted one no longer gets
  this machine's summary or full home paths unless `anatomy.include_in_hosted_prompt` is `true`. The video keyframe
  check judges the address the vision model is built with, including one set by its address variable
  (`OPENAI_COMPATIBLE_BASE_URL`, `VLLM_BASE_URL`, `LM_STUDIO_BASE_URL`, `TENSORFOLD_BASE_URL` or the one named in
  `base_url_env`), by the same rule as the rest, so a server on the internet is warned about; `oara doctor` reads that
  variable from the env file, as the daemon does. An IPv6 address written without brackets, and a host name that
  starts with `0x`, are now read correctly.

## 0.10.8 (2026-12-27)

### Before you upgrade

- Update Beacon to 0.6.10 to add, edit, test and remove home machines and to choose one as your main model. Beacon
  0.6.9 and earlier do not show these.
- If your main model is a vLLM, LM Studio or OpenAI-compatible server, Prometheus now asks it at start for its context
  window and, when `model.model` is blank, for the model it serves. When the server reports a window, chats are sized
  to it instead of `context.effective_limit`; set `context.model_overrides.<model>.effective_limit` to keep your own
  number.
- Switching your main model away from your own machine, to a cloud model or another machine (in Beacon or with
  `PUT /api/model`), now first saves that machine under `backends:` as `home` (or `home_2`, `home_3`, …) with its
  address, key variable and any context window you set, so you can switch back. A key written in `model.api_key`
  moves to the env file with it.
- Bots on LM Studio, TensorFold or an OpenAI-compatible server at a home address (this computer, a private or
  Tailscale address, or a local name) now count as running on your own hardware, like llama.cpp, Ollama and vLLM bots:
  their background runs wait behind your chats (one at a time by default, `bots.max_concurrent_local_background`) and
  do not count toward their daily spend limit. An OpenAI-compatible server on the internet still counts.
- A fallback model on vLLM, LM Studio, TensorFold or an OpenAI-compatible server is now treated as local, like
  llama.cpp and Ollama: a turn that falls back to it gets the local tool list, with some tools sent in short form.
- A `vllm`, `lm_studio` or `openai_compatible` machine already listed under `backends:` was refused at start by 0.10.7
  (with the reason logged); 0.10.8 loads it and checks it like the others.
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Providers: `backends:` now accepts `vllm`, `lm_studio` and `openai_compatible` alongside `llama_cpp`, `ollama`
  and `tensorfold`, with an optional `api_key_env` on any backend other than `ollama`. They are probed with
  setup's own server identification, every served model id is listed in `available_models`, and vLLM LoRA adapters
  take their parent model's context window.
- Providers: one shared list of local providers now drives the backend registry, bot local-queue and spend
  accounting (including `lm_studio`, `tensorfold` and `openai_compatible`), worker routing, fallback and telemetry.
  An `openai_compatible` server on the internet still counts toward a bot's daily limit; one at a home address does not.
- Web: `GET /api/model` treats a blank saved `model.model` on a local server as "ask the server", so nothing is
  marked pending for a restart when provider, key variable and address match what is running. A name saved for llama.cpp
  or TensorFold is a hint and is not marked pending either.
- **Added**: Owner-only home-machine management routes under `/api/backends` (capability `backend_settings`): live server checking (`POST /api/backends/check`), comment-preserving config and 0600 env-file saving (`PUT /api/backends/{name}`), fallback-aware removal with chat migration (`DELETE /api/backends/{name}`), and synthetic tool-call health verification (`POST /api/backends/{name}/test`), updating the live `BackendRegistry`, `ModelRouter`, and fallback target in place without a restart.
- **Added**: `PUT /api/model` now accepts `{"backend": "<name>"}` to select a saved home machine from `backends:` as the main model (applying on restart), automatically saves an unregistered local `model:` entry under `backends:` as `home` (or the next free name) before switching away so there is always a way back, and `OpenAICompatProvider` now reads `"reasoning"` stream deltas alongside `"reasoning_content"` for newer vLLM releases. The saved machine keeps the context window you had set (`context_limit`), and a key written into `model.api_key` moves to the env file with it.

## 0.10.7 (2026-12-25)

### Before you upgrade

- Update Beacon to 0.6.9 first. A routine missed while the machine slept or the daemon was off now runs once when it
  comes back, by default (`missed_policy: run_once`, within `missed_window_hours`, default 6); set
  `missed_policy: skip` to wait for the next slot instead. Beacon 0.6.7 and 0.6.8 choose "skip" by leaving the field
  out, so with 0.10.7 a "skip" chosen there would stay `run_once`; Beacon 0.6.9 sends it. The first start after
  upgrading replays nothing.
- Bots on local backends now run one background turn at a time and give way to your chats
  (`bots.max_concurrent_local_background`, 1–4, default 1). If you run several local bots at once, they now queue;
  raise the setting if your machine can serve more.
- A local pillar you already run now also observes your Telegram, Slack, Discord and `POST /api/chat` turns, not only
  Beacon's; with `pillars.shadow.content: true` it reads their message text too. Set it to `false`, or switch the
  pillar Off, if you don't want that.
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- Bots: unattended background turns on local backends (`local`, `ollama`, `llama_cpp`, `mlx`, `vllm` and the like)
  now give way to your interactive chats. They run one at a time by default (`bots.max_concurrent_local_background`,
  1–4) and yield between model calls while you are chatting. Cloud and API bots are not queued. A queued run does
  not hold its bot, so you can chat with that bot or hand it work meanwhile. Time spent queued or yielding does not
  count toward `bots.unattended_run_timeout_seconds`; `bots.local_queue_timeout_seconds` (default 2 hours) caps it,
  and a run that hits the cap says it was waiting for the local model. Pause Everything, disable and delete drop
  queued runs, and a run queued across a pause does not start after you resume.
- Bots: work a bot hands off with `delegate_to_bot` during your chat with it is part of that chat, through the whole
  chain: it never queues behind background runs and never yields (delegated bots still run unattended for
  approvals). A chat with a bot on a cloud model no longer holds back local background bots. Other chats still do,
  whatever model they use, because a chat can switch models between rounds.
- Bots: a routine missed while the machine slept or the daemon was off runs once when it comes back, if the missed
  slot is within `missed_window_hours` (1–72, default 6), as routines did before while the daemon stayed up. Set
  `missed_policy: skip` to wait for the next slot instead; it is written to the bot's YAML, and each skipped run is
  logged. Widening either setting asks you to confirm, and editing a routine without these fields keeps its
  current values. Pause Everything and disabled bots or routines are never replayed, and the first start after
  upgrading replays nothing.
- Bots: `GET /api/bots` adds `local_queue` and `runs_summary` (the last 24 hours' runs counted by status, including
  `max_turns`, plus catch-ups and cost), and `GET /api/bots/{id}` adds `recent_runs` and each routine's missed-run
  settings. The server advertises the `bot_wake_catchup` and `bot_run_summaries` capabilities.
- Bots: unattended bot runs (routines, triggers, handoffs, and unattended manual runs) now receive a request-only
  wrap-up notice on each remaining round once remaining turns or tool calls drop to the low-budget threshold, with
  updated counts each round and no saved-history pollution; attended bot chats are unchanged.
- Bots: hitting `max_turns_per_run` or the tool-iteration cap now records a distinct `max_turns` status and
  `stop_reason` across `BotRunner` history, `BotRoutineScheduler`, webhook/channel triggers, `GET /api/bots`, and
  `GET /api/bots/{id}`, and `delegate_to_bot` warns when a peer bot stopped at its turn limit so the caller knows
  the partial answer may be incomplete.
- Bots: internal bots can watch local folders (`watch_folders`: path, glob, prompt, cooldown). A file dropped
  there starts a run once two checks of the folder (about 10 seconds apart) find it unchanged, so a copy still
  in progress waits; a file's own date is never used, so files copied with their old dates work. Bursts are
  batched by `cooldown_seconds` (10–86400, default 60), and at most 16 folders per bot. Each folder has at
  most one run at a time, even when several triggers or bots watch it: files that arrive meanwhile wait and go
  together in the next run. If a bot keeps starting itself by saving into a folder it watches, each run
  started only by files that appeared while the run before was going waits twice as long as the last, up to a
  day; a file you drop in while no run is going still runs as usual, and nothing is dropped. Only files
  directly in the folder are watched, not subfolders, and files dropped while Prometheus is stopped do not
  start a run. A folder that cannot be read in full (missing, unreadable, or over 10,000 entries) is skipped
  and logged once until it can be read again. Paths are refused if they are the filesystem root, your home
  folder, Prometheus's own data or config folders, another bot's folder, a denied path, or a symlink. If a
  saved folder becomes one of these later, only that trigger stops, with the reason shown on the bot; saving
  the bot again asks you to fix or remove it, and disabling it always works. Internet-facing bots cannot use
  them. Adding, enabling or widening a folder trigger asks you to confirm, and Pause Everything stops them:
  files that appear while paused never start a run.
- Bots: a folder trigger run that never starts (Pause Everything, the bot over its daily budget, or the local
  model staying busy past `bots.local_queue_timeout_seconds`) keeps its files: they go with the next run, and
  the run's history entry says how many (`kept_for_next_run`). While the reason lasts, each refusal in a row
  doubles the wait, from the cooldown up to a day, so an over-budget bot does not retry every minute; once the
  pause is lifted, the budget allows the run or the local model is free, the files go at the next check.
  Meanwhile other triggers on the same folder go first. A run that already began is never retried, since it
  may have acted.
- Bots: known limit: two bots that save into each other's watched folders keep starting each other, as often
  as their run time and cooldown allow (with quick runs and a 10-second cooldown, about 180 runs an hour). The
  watcher cannot tell a file another bot saved from one you saved, so it does not slow this down. Do not point
  two bots at each other's folders; turning off either trigger, or Pause Everything, stops it.
- Bots: `GET /api/bots/{id}/files` lists a bot's workspace and `GET /api/bots/{id}/files/read` previews a file
  (up to 500 entries, 256 KiB; symlinks and special files refused). Both are operator-only. The server
  advertises the `bot_folder_triggers` and `bot_files` capabilities.
- Pillars: a settings API for local pillars, for Beacon's Pillars page (capability `pillars`). `GET /api/pillars`
  lists each configured pillar with its mode, state (not set up, off, idle, starting, running, stopped after
  errors), the version and model it reported, whether it reads messages, and seven days of counts: suggestions
  made and used, guard flags, median time and errors. Counts only, never message text or skill and tool names.
  `PUT /api/pillars/{id}` switches it between Off and Watch only and sets whether it can read messages, with no
  restart: the change applies from the next message, and a reply already running finishes as it started. Only
  `pillars.shadow.enabled` and `pillars.shadow.content` are saved, with the config file's comments kept, and a
  change that cannot be saved is not applied. The pillar's command line is never shown or accepted. Owner only:
  a chat-only device is refused.
- Pillars: a configured pillar now also observes Telegram, Slack, Discord and `POST /api/chat` turns, not only
  Beacon's. With no pillar configured nothing changes.
- Pillars: Help mode for a local pillar, skills only. With `pillars.shadow.apply: [skill_surface]` (Help on Beacon's
  Pillars page), a turn you started waits at most 0.5 s for the pillar's skill pick; a pick at or above
  `pillars.shadow.skill_min_confidence` (new, default 0.40) of a skill the run may already use is shown to the model
  as a suggestion: the skill's name and description, on your message in that request only. Nothing is saved to the
  conversation, the offered tools and system prompt do not change, and every tool call still goes through the gate
  and approvals. When the pillar is at least as sure of a tool this run already has (say `message` for "Send 'running
  late' to my Slack"), no skill is suggested. A bot's own runs (routines, webhooks, hand-offs) get no suggestion. Tool picks and the guard stay record-only: `apply` refuses
  `tool_surface` and `pre_tool_guard`. A shown pick's `hook_calls` row is marked `applied = 1`. The settings API now
  offers `help`; it writes `apply: [skill_surface]`, and Watch writes `apply: []`.
- **Computer use hardening & privacy floor:** added multi-language high-consequence button labels (Latin + CJK/Cyrillic/Hebrew/Arabic), code-enforced negative goal constraints (`"don't send it"`, `"without closing"`), a hardcoded unlocked password-manager vault floor, and additive `computer_use.privacy.{private_apps,private_sites}` denylists enforced across binding, execution, and thumbnail capture.
- **Passive read-only Window Watch (`computer/watch.py`):** added read-only `WatchManager` and person-only `/api/computer/watches` endpoints (`shows`, `gone`, or `progress` on a bound window) with 2-poll flicker debounce, password-oracle and vault floors, and `computer_watch_update` SignalBus events.
- Tools (`web_fetch`): oversized responses now append an explicit truncation notice showing kept vs. total characters
  and stating that omitted fields were not fetched and must not be inferred; HTML-to-text extraction and SSRF DNS
  resolution (`check_url` and `guard_request_hop`) run off the asyncio event loop via `asyncio.to_thread`.
- Tests: the unattended-approval tests wait for the approval request to appear (up to 5 s) instead of a fixed
  20–30 ms sleep, which failed on slow CI runners. A sample path in the approval-prompt test is now generic.
- Tests: the floor tests (`test_cron_floor.py`, `test_devices_db_floor.py`, `test_pause_floor.py`,
  `test_startup_floor.py`, `test_state_floor_keys_launch.py`, `test_trusted_state_floor.py`) no longer write to the
  audit store of whoever runs the suite. They unset `PROMETHEUS_DATA_DIR` and `PROMETHEUS_CONFIG_DIR` to test the
  default layout, so the gates they built kept their audit store in the real `~/.prometheus/data/security/`, and
  every local run added test decisions to the live `audit.db` and `permission_audit.jsonl`. Those gates now keep
  their audit rows in a temporary folder and judge the same paths as before. Rows that earlier runs added are left
  in place.

## 0.10.6 (2026-12-22)

### Before you upgrade

- Interactive `oara` on a terminal now counts as you being there. Network and install commands you ask for
  (`curl`, `pip install`, `git push`) run instead of being refused, and anything that still needs a yes asks
  `Allow this once? [y/N]` on the terminal (default No). `--once`, `--worker`, piped chats, scheduled jobs, bots
  and subagents keep the background rules.
- Cron jobs now stop with the daemon: when you stop or restart it, a job that is still running is stopped too,
  with anything it started — your own jobs as well as the agent's. Let a long job finish before you restart.
- The new `beacon-skin` skill's preview card needs Beacon 0.6.8; Beacon 0.6.7 shows it as a plain code block.
- On a machine without a GPU, Instinct's `--local` start can take more than 30 seconds. If the shadow pillar times
  out at startup, raise `pillars.shadow.startup_timeout_s` (up to 120).
- No AppArmor profile change since 0.10.5. If you upgrade from an earlier release, reinstall
  `deploy/apparmor/prometheus-bash` from the git tag and reload it as 0.10.5's notes describe (sha256
  `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`).

### Changes

- **Interactive `oara` on a terminal is now treated as you being there**, as Beacon and Telegram already are. It used to count as a background run, so `curl`, `pip install` and `git push` were refused with "no approver available". Network and install commands you ask for now run, and anything that still needs a yes (a write outside the workspace, an MCP tool, a sensitive upload, an always-ask action) asks `Allow this once? [y/N]` with the whole command or path shown, a window at a time if it is long. The default is No; Ctrl+C and Ctrl+D are also No, and one yes covers one call. A relative path is checked against the denied paths before you are asked. In that chat, model text, tool output and log lines are printed without terminal control characters, and shells the agent starts are not handed your keyboard. `--once`, `--worker`, a chat whose input or output is piped, scheduled jobs, background tasks, bots and subagents keep the background rules, and no denied path, blocked command, mode or default changed.
- Cron jobs now run in their own session with no input. When the daemon stops, a job that is still running is stopped with it, together with anything it started — your own jobs as well as the agent's. A job that times out is stopped the same way.
- Skills: new built-in skill `beacon-skin`. The agent designs a Beacon skin as a live preview card in chat, and
  you click Apply to use it. The preview card needs the next Beacon release (0.6.8); Beacon 0.6.7 shows it as a
  plain code block. The skill is loaded on demand, so the standing system prompt gains one line ("1 additional
  skill available on demand").
- Pillars: default `pillars.shadow.points` to `[skill_surface, tool_surface, pre_tool_guard]` (matching OAra Instinct's live observe-only points; `enabled: false` and `content: false` remain off by default) and add `docs/guide/instinct.md` documenting local shadow setup, privacy defaults, and opt-in `content: true`.
- Pillars: add `pillars.shadow.startup_timeout_s` (default `30.0`, bounded `1–120`s on the background `pillars-shadow` thread; never blocks a turn) and update `docs/guide/instinct.md` to lead with the `oara-instinct[local]` PyPI single-process path (keeping `content: false` recommended and the loopback HTTP server path as the alternative for `0.10.5`).
- CI/deploy: the dependency audit ignores `CVE-2026-137940` (GHSA-rr9w-vmjp-9cg9) in Pillow 13.0.0 until Pillow ships a fix (13.0.0, the latest, is affected, so no lock move clears it). The flaw is a SIGFPE crash in Pillow's `ImageMath` integer divide and modulo; Prometheus uses only `PIL.Image`, never `ImageMath`, so no code path reaches it. Pillow is a base dependency, so this one is ignored in both the CI audit (`.github/workflows/ci.yml`) and the deploy gate (`scripts/deploy.sh` G2), while every other advisory still fails. Remove when Pillow ships a fix.
- Parity tooling: `scripts/parity/rerecord.py --standin-primary` serves the primary side from the committed
  exchanges too, so a re-record whose only request change is a tolerated one (e.g. `--tolerate-skill-tail
  SCENARIO:primary`) uses no live model and reads nothing from the deploy config. A re-record still runs on
  x86_64 Linux with the default root `/tmp/prometheus-parity`: the goldens carry that host's `- Architecture:`
  line and `/tmp` paths, which `normalize.py` leaves as they are. Tooling only; no golden changes.
- CHANGELOG: the 0.10.5 AppArmor note now says to reinstall the profile from the git tag; the sdist does not ship `deploy/`.

## 0.10.5 (2026-12-20)

### Before you upgrade

- Linux installs that use the AppArmor profile: `deploy/apparmor/prometheus-bash` changed (it now covers bots'
  browser profiles). Reinstall it from the git tag (the sdist does not ship `deploy/`) and reload it, then check its hash:

  ```bash
  sudo install -m 0644 deploy/apparmor/prometheus-bash /etc/apparmor.d/prometheus-bash
  sudo apparmor_parser -r -W /etc/apparmor.d/prometheus-bash
  sha256sum /etc/apparmor.d/prometheus-bash
  ```

  The hash should be `6c19fa39878053ec2b7695a93acc19533f99ccc48982a89fb1f0ad5dcf369a6b`. Your own rules in
  `/etc/apparmor.d/local/prometheus-bash` are left alone.
- OpenShell: the sandbox image (`packaging/openshell/Dockerfile`) now sets `PROMETHEUS_NONDUMPABLE=0`, so the daemon
  inside it stays dumpable. OpenShell 0.1.12's network broker reads a process's memory to check each `connect(2)`,
  and it cannot do that for a non-dumpable process, so every connection the daemon made was refused. Little is
  lost inside the sandbox: its shell already runs as the same user, and OpenShell's filesystem and network policy
  stay the boundary. Everywhere else the default is unchanged; the boot log and `/api/status`
  (`runtime.nondumpable_state`) say which applies.
- Bots and approvals:
  - Payment and phone-call actions through connectors now always ask the owner. No standing grant (including one
    saved earlier), `/approve all` or autonomous mode covers them. An unattended bot that reached one of these
    actions through a grant now fails at that step, unless its `bot.yaml` sets `approval_mode: ask`, which suspends
    the bot until you approve and then resumes it (for up to `bots.unattended_approval_timeout_seconds`).
  - A bot now finds and loads only the skills listed under `skills:` in its `bot.yaml`; a bot with none listed gets
    no skills. If a bot used one of your skills, add it to its list.
  - Connector tools (`mcp_tools`), skills (`skills`) and a browser (`browser:`) are given per bot in `bot.yaml`, and
    adding any of them asks you to confirm.

### Experimental: Instinct (off by default, observe-only)

[Instinct](https://github.com/OAraLabs/OAra-Instinct) is a separate local decision pillar. Prometheus can now ask it which
skills and tools to surface for a turn and whether a tool call looks like a prompt injection (`skill_surface`,
`tool_surface`, `pre_tool_guard`). Its answers are recorded in `hook_calls` and never applied: they do not change a
turn, the tools offered or any approval. It is off by default. With `content: false` (the default) Instinct sees only
option ids, never your conversation; `content: true` sends redacted, bounded content, and only to a pillar that
declares itself loopback-only.

To try it, install Instinct, run its model server on loopback, and add this to your config (with the absolute path
of Instinct's interpreter; the pillar starts with a scrubbed environment):

```yaml
pillars:
  shadow:
    enabled: true
    command: ["/path/to/OAra-Instinct/.venv/bin/python", "-m", "instinct.serve",
              "--endpoint", "http://127.0.0.1:8097/v1/systemone",
              "--model", "OAraLabs/OAra-Instinct-1.7B",
              "--points", "skill_surface,tool_surface,pre_tool_guard"]
    points: [skill_surface, tool_surface, pre_tool_guard]
```

Set `points` as shown: the default point, `tool_choice`, is not one Instinct serves out of the box.

- **Pillar shadow seam (`pillars.shadow.points`, `pillars.shadow.content`):** adds opt-in observe-only `skill_surface` (`turn_start`), `tool_surface` (`turn_start`), and `pre_tool_guard` (`pre_tool_use`, native 3-way `allow` / `block` / `escalate`) shadow consults beside `tool_choice`. Both `pillars.shadow.enabled` and `pillars.shadow.content` default to `false` (with `content: false` or on ephemeral sessions, all content fields — including skill/tool catalog descriptions and `auto` skills — are sent empty/omitted; with `content: true`, goal, head+middle+tail-bounded prior tool outputs, tool inputs, and catalog descriptions pass through Prometheus's redactors including `redact_secrets` and are sent only when the local pillar declares `{"network": "loopback-only"}` in its startup `hello` frame, otherwise a warning is logged and content is stripped). Answers are recorded strictly content-free in `hook_calls` (allowlisted choice IDs and machine reason codes only, `applied = 0`) and never alter turns, tool schemas, or approvals.

### Changes

- Docs: CONTRIBUTING.md and the pull request template list every check that must pass (ruff, the mypy gate and the generated-reference check too), count privacy settings (what may be sent to hosted models) as a two-review area, and no longer offer "N/A" for the changelog; CODEOWNERS is removed.
- macOS: the shell's boot check no longer leaves its small disk image attached. It finds the image's
  device from `hdiutil`'s structured output, detaches it with retries (`-force` only as the last resort),
  checks that it is gone, and logs a warning if it is not.
- Bots: an internal bot can be given specific connector (MCP) tools with `mcp_tools` in its `bot.yaml`, without widening its profile. Only tools the connector marks as safe for bots (`unattended_safe_tools`) are admitted, internet-facing bots cannot have any, and adding tools asks the owner to confirm. `/api/bots` shows the list.
- Approvals: payment and phone-call actions through connectors now ask the owner every time: payment and money-transfer connectors, and actions named like pay, refund, transfer, checkout or place_call. No standing grant, `/approve all` or autonomous mode covers them. `security.always_ask_tools` adds your own tools to that list.
- Bots: `approval_mode: ask` in `bot.yaml` (internal bots only; the default stays `fail`) lets an unattended bot pause and wait for the owner's approval instead of failing, for up to `bots.unattended_approval_timeout_seconds` (default 1800). Disabling or deleting the bot, or setting it back to `approval_mode: fail`, withdraws its pending approvals. `/api/bots` shows `approval_mode` and `pending_approvals_count`.
- Bots: `skills` in `bot.yaml` assigns skills to a bot. A bot can find and load only the skills assigned to it, and adding a skill asks the owner to confirm. `/api/bots` shows the list.
- Bots: an internal bot can use the browser with a profile of its own: `browser:` in `bot.yaml` (`enabled`,
  `persistent`, and `allowed_domains`, up to 32 public hostnames or `*.domain` wildcards). Every navigation,
  subresource and redirect hop is checked against that list; a page that leaves it is blanked. Internet-facing
  bots can't have a browser, and turning it on, keeping its profile or adding a domain asks the owner to
  confirm. A kept profile lives in `<config dir>/bots/<bot_id>/browser-profile`, which the file tools and the
  agent's shell are refused on every platform (the Linux AppArmor profile changed for this). Owner-only routes
  under `/api/bots/{bot_id}/browser-session` show the session, open a visible browser on the daemon's machine to
  sign in, and delete the profile.
- Bots: `triggers:` in `bot.yaml` starts a bot from a signed webhook (`POST /api/bots/{bot_id}/triggers/{trigger_id}`:
  HMAC-SHA256 with a secret named by `secret_env`, a replay window, a 64 KiB body limit and rate limits) or from
  messages in one `slack`, `telegram` or `discord` channel (optional sender allowlist, mention-only and prefix). A
  triggered run is unattended and its event is marked as untrusted content. `GET /api/bots/{bot_id}/triggers`
  (owner only) lists the triggers and recent runs, never a secret value.
- Bots: `delegates_to:` (up to 8 bots; not on internet-facing bots) gives an internal bot a `delegate_to_bot`
  tool that hands a task to one of those bots, with a depth limit (3), a fan-out limit (5) and deadlock
  detection. The other bot runs unattended, with none of the caller's credentials or approvals. Bots still
  cannot message each other with `sessions_send`.
- Tools: `tool_search` marks each match with `already_loaded` and says when a tool can already be called
  directly, so a model stops searching for a tool it has. An empty query also lists the already-loaded tools.
- Added owner-only media generation proxy routes (`GET /api/media/providers` and
  `POST /api/media/generate`) so local companion extensions can generate images
  and videos through Prometheus's configured provider credentials (the xAI
  sign-in, else `XAI_API_KEY`, and `GEMINI_API_KEY`) without ever
  handling raw credentials.
  Media downloads send the Gemini key only to the Gemini API's own host
  and drop it on any cross-origin redirect, and each download hop connects to the
  address that passed the public-IP check.
  A failed media download or an upstream refusal answers 502 with the upstream
  status in the body, never the upstream's own 401/403.
- Added a studio-only device credential for OAra Studio. Only the master token can mint it, with
  `POST /api/devices {"studio_only": true}`. It may call the two media routes Studio uses
  (`GET /api/media/providers` and `POST /api/media/generate`) and nothing else, not yet the speech
  routes. The WebSocket, `/acp` and loopback browser origins
  all refuse it.
  Its media generation is held to a daily estimated spend cap: `web.studio_device.daily_cap_usd`,
  default $5, with `image_usd` and `video_second_usd` estimates. A request over the cap answers 429
  before the provider is called.
  It may use only each provider's default model, the one its estimate prices.
- Extensions: the read proxy (`GET /api/extensions/{name}/v1/…`) accepts a bounded set of query parameters
  (`limit` 1–200, `before`, `device`, `room`, `tier`; length-limited, no control characters) and forwards only
  those. Any other parameter still answers `400`. An extension's manifest can narrow the list per read path with
  `read_params`.
- Security: defensive hardening of how approval cards read an action's preview.
- Docs: the `computer_use.targets` comment explains local and remote NOCA targets; NOCA is described as CA-pinned only when `ca_file` is set; the OpenShell guide covers `--provider` setup (`PROMETHEUS_TELEGRAM_TOKEN`, profile import) and the Telegram file-download limit, and describes the broker's `process_vm_readv` `EPERM` as observed rather than caused by Docker's seccomp profile.
- Computer use: add opt-in `NocaDriverAdapter` (`computer_use.driver: noca`) implementing Prometheus's `Driver` protocol over NOCA's standalone HTTPS `computer_controller` (CA-pinned when `ca_file` is set) (`macos_ax`, `windows_uia`, `linux_atspi`), with strict TLS/loopback-by-default validation, `Element.bounds` geometry support, password/protected capture gating, and controller-backed readiness preconditions.
- Security / OpenShell: `make_nondumpable()` now honours `PROMETHEUS_NONDUMPABLE=0` (logging the skipped state at boot and reporting `runtime.nondumpable_state` on `/api/status`; default unchanged), and `packaging/openshell/Dockerfile` sets it so OpenShell 0.1.12's seccomp-unotify network broker can mediate daemon `connect(2)` calls; updated `docs/guide/openshell.md` with OpenShell 0.1.12, `arm64`, Policy DNS, and `service expose` notes.

## 0.10.4 (2026-12-17)

### Before you upgrade

- The agent's shells no longer get `SSH_AUTH_SOCK`: ssh from the agent's shell now needs a key file the shell may
  read (its own key, or `~/.ssh` with `security.bash_allow_ssh`), and ssh to this Mac itself is refused.
- Installers that add a line to your shell startup files or git's configuration (`brew shellenv`, `rustup`, `nvm`,
  `conda init`, `git config --global`) now stop with a permission error when the agent runs them on macOS, and the
  file tools refuse those files on every platform. Add the line yourself.
- On macOS the agent's shell can no longer change app preferences (`defaults write`); reading them still works.
- A daemon or CLI that cannot open its security audit store (`<data dir>/security`) now stops at startup with an
  error naming the folder, instead of running unaudited.

### Changes

- Security: defensive hardening of the shell and file-tool floors. On macOS, the Seatbelt profiles around the agent's
  shell and outside agents state more of what they refuse, the boot check measures more of it, and `oara doctor` has
  a new "Mounts over denied folders" row (a warning: expected only if you keep such a folder on its own volume). The
  boot check takes about three seconds longer on a Mac. On every platform, file tools refuse writing your shell
  startup files, git's own configuration and the folders whose contents start at login; on macOS the agent's shell
  refuses them too. Edit those yourself: an installer the agent runs that adds a line to them (`brew shellenv`,
  `rustup`, `nvm`, `conda init`, `git config --global`) now stops with a permission error, so add its line by hand.
  The agent's shell on macOS can no longer change app preferences (`defaults write`); reading them still works.
  With `security.bash_allow_ssh` on, the agent's shell still cannot change `~/.ssh/config`, `rc` or the authorized
  keys (the setting is for using your keys), and cannot read a key that logs in to this Mac's own account (its
  public half is in your `authorized_keys`); give the agent a separate key for remote hosts. Shells the agent runs
  no longer get `SSH_AUTH_SOCK` and cannot reach an ssh or gpg agent (launchd's, 1Password's, Secretive's, gpg's, or
  an `IdentityAgent` your ssh config names), nor ssh on `localhost`; ssh to other hosts still works with a key the shell may read
  (`security.bash_allow_ssh`), not through your ssh agent. The agent's
  shell also cannot move or rename those sockets or the folders above them, so keep an `IdentityAgent` socket
  outside your project folders (an `IdentityAgent` written with `${VAR}` or `%` tokens other than `%d` is not
  recognised). On macOS a
  protected folder that is a link (for example a `~/.ssh` kept in a dotfiles folder) is now protected at its target
  too. A checkpoint restore no longer writes your startup files back.
- Security: the security gate's audit store (`<data dir>/security`: `audit.db` with its -wal/-shm/-journal files, and `permission_audit.jsonl`) is refused to the file tools and to a confined shell on macOS (Seatbelt), for reads as well as writes, like the other floored state, including a store the owner linked elsewhere. Defensive hardening: nothing a model's tool does needs the store. The shipped `security.denied_paths` default gains the folder; an install still on the previous default list moves to the new one. A safety check's refusal is now written to the logs and to telemetry as "Blocked by a safety check." (with the audit row's timestamp in the log); its full reason is kept in the audit store only. Only a Prometheus started from inside the confined shell, which the floor refuses the store, runs without an audit trail (with a warning); that is read from the floor's own marker (its AppArmor label on Linux; on macOS the Seatbelt profile now also refuses listing the empty `/private/var/empty`). Anywhere else, a daemon or CLI that cannot open its audit store stops at startup with an error naming the folder, instead of running unaudited.
- Permissions & tools: when nobody can approve a call (the CLI, `--once`), the refusal now says so ("no approver available") with the gate's reason, and a relative-path refusal adds "retry with an absolute path inside the workspace". When the owner says no, or an approval times out, the model is told only "The owner did not approve this action. Do not retry it another way; ask the owner.", with no reason or path hint. Reasons from a safety check (exfiltration, always-blocked commands, the network/install patterns), refused or held for approval, reach the model only as "Blocked by a safety check.", in a tool call's result, in a refused background task or cron job (`task_create`, `task_get`, `cron_create`, and the cron API), and when read back through `audit_query` (the audit log marks those rows, and flags older ones once when it upgrades); other reasons the model sees, including a hit on the owner's own `denied_commands` list, are capped at 300 characters. The full reason stays in the audit log, telemetry and the approval card. `write_file` and `edit_file` ask for absolute paths inside the workspace. No approval or security decision is relaxed.
- Bots: stamp every bot routine tick with the current local date and time in
  `gateway.cron_timezone` so persistent routine sessions write today's dated files instead of
  reusing a stale date from prior runs, and populate `last_run_at`, `last_status`, and
  `last_routine` on `/api/bots` and `/api/bots/{bot_id}` from `BotRunner`'s run history.
- Tests: the read-only audit database test is skipped when the suite runs as root, which ignores the file mode it relies on.
- Tests: the phrase cutter's hostile-input test compares CPU time with ordinary prose of the same size and with a quarter of the same input, instead of a one-second wall-clock limit that a slow CI runner exceeded.

## 0.10.3 (2026-12-16)

### Before you upgrade

- Bot routines now run on `gateway.cron_timezone` (default `America/New_York`), not UTC. If you moved a routine's schedule to make up for UTC, move it back when you upgrade, or it fires that many hours late.
- Beacon's connector gallery for owner devices (Beacon 0.6.5) needs this version of the daemon.

### Changes

- MCP: owner devices (such as Beacon's one-click Mac pairing) can add, change, remove and sign in to MCP servers that are public remote `https://` URLs. Local `stdio` commands, plain `http://`, and loopback, LAN and other private addresses still need the main API key. `GET /api/mcp/servers` reports the caller's `write_scope` (`all`, `remote_https` or `none`). A server an owner device adds always connects through the SSRF guard (HTTPS, public addresses checked at connect time, no redirects), and changing a server's URL drops its stored headers unless new ones are given. `mcp.rest_management: false` still refuses everyone.
- Computer use: normalize Unicode NFKD / format (`Cf`) / combining (`Mn`) / non-whitespace control (`Cc`) characters in high-consequence label checks and `cap_app_text`, fail closed on unresolved element tokens, and inspect enclosing dialog/alert ancestors (including nested layout containers and tokenless accessibility nodes) so generic buttons inside destructive confirmation dialogs always require approval.
- Computer use: expand `RuleChooser` deterministic spoken-command grammar (polite conversational lead-ins when followed by a recognised action verb, `press key <key>` and two-word spoken key names, symmetric sequenced key folding, and NFKD/`Cf`/`Mn`/`Cc` label normalization) so natural voice commands resolve locally without falling through to ambiguous matching.
- Web: `web.cors.allow_loopback_ports` (default `false`) lets a page served from a loopback port that
  changes on each launch (`http(s)://127.0.0.1`, `localhost` or `[::1]` on any port) reach the API and
  the WebSocket bridge, but only with a scoped device token and only on scoped-device routes. The main
  API key, owner devices, upload-only and ACP credentials, and a daemon with auth off are refused
  (`403`, or `4403` with no frames on the WebSocket). `/acp`, approvals (routes, push frames and feed
  rows), uploads and operator-only routes are always refused to such a page. Listed
  `web.cors.allowed_origins` and the daemon's own dashboard behave as before.
- Bots: `BotRoutineScheduler` now evaluates bot routine cron schedules in `gateway.cron_timezone`
  (default `America/New_York`, matching `CronScheduler`) instead of UTC, and `gateway.cron_timezone`
  is documented in `config/prometheus.yaml.default`. Routines previously written for UTC will fire at
  a different hour after upgrading.
- Docs: CONTRIBUTING.md explains how changes are reviewed and merged, and pull requests open with a checklist; the README is refreshed for 0.10.2.

## 0.10.2 (2026-12-13)

### Before you upgrade

- The agent's default working folder can change. When the daemon's own folder is outside every `security.workspace_root`, a conversation that has no workspace of its own now works in the first workspace root that exists instead of the daemon's folder, and file tools resolve relative paths there. If you relied on relative paths landing in the daemon's folder, give the session a workspace (`/workspace <folder>`) or use absolute paths.

### Changes

- Workspace: when the daemon's own working folder is outside every `security.workspace_root`, a conversation with no workspace of its own now works in the first workspace root that exists, as the bash tool already did. The system prompt names that folder, file tools resolve relative paths there (a relative write inside it is no longer asked about; `../` out of it still asks), `/workspace` with no argument and `GET /api/sessions/{id}/workspace` (new `work_folder` field) name it. The daemon's own folder, and what starts there (hooks, stdio MCP servers, scheduled jobs without a `cwd`), does not change.
- Models: in `GET /api/models`, each model you added to a provider's list carries `"removable": true`, so a client offers a remove button only where `DELETE /api/models/{preset}/choices/{model}` accepts it (never the built-in list or the default model). The catalog note now says newer model names can be added from the chat model picker without a restart.
- MCP: `POST /api/mcp/servers/{name}/oauth/start` accepts an optional `client_secret` with a pre-registered `client_id`, for providers that do not offer dynamic client registration. The secret is kept with the server's tokens in `~/.prometheus/data/mcp_oauth.json` (`0600`, which the agent's tools and shell cannot read), is used only when the daemon talks to the provider, and is never logged or returned. With Google as the provider, sign-in asks for offline access so the tokens refresh on their own.
- Releases: the release build no longer fails with "disappeared after creation" when GitHub's release list lags behind the new draft; it waits for the list and re-fetches the draft by id.
- Examples: a docstring and a test use a generic app instead of a product-specific one; the tracked-files check now reads `.mailmap` too.

## 0.10.1 (2026-12-12)

### Before you upgrade

- Linux: the AppArmor profile `deploy/apparmor/prometheus-bash` changed (it now denies the agent's shell the new MCP sign-in token file, `~/.prometheus/data/mcp_oauth.json`). Reinstall the profile when you deploy this version.
- `POST /api/chat` now answers `429`, `502` or `504` with a `kind` when the model provider fails (rate limit, provider error, timeout), instead of `500`. If you relay chat requests or use a scoped device token against this route, check that your client handles those codes.
- With `security.approval_queue.enabled: true` and `web.enabled: true` and no Telegram, a call that needs approval now waits up to 30 minutes for an owner to answer in Beacon. Before, it was refused within seconds.
- Beacon's browser sign-in for MCP connectors (Beacon 0.6.3) needs this version of the daemon.

### Changes

- MCP: remote (HTTP/SSE) MCP servers can sign in with OAuth 2.1 and PKCE, and their tokens refresh on their own. Owner-only routes start and finish a sign-in (`POST /api/mcp/servers/{name}/oauth/start`, `.../oauth/complete`) and sign out (`DELETE /api/mcp/servers/{name}/oauth`, which also revokes the token at the provider when it offers a revocation endpoint); `GET /api/mcp/servers` shows each server's sign-in status, never the token. Tokens are kept in `~/.prometheus/data/mcp_oauth.json` (`0600`), which the agent's tools and shell cannot read or write. Sign-in talks only to HTTPS servers on public addresses and checks the server's metadata before trusting it; a token is only ever sent to the server it was issued for. Deleting a server, or changing its URL, removes its tokens.
- Computer use: opt-in local VLM candidate chooser and coordinate grounder (`computer_use.vlm_grounder`), hardened to refuse redirects, public/DNS-to-public IPs, and IPv6 transition forms while framing on-screen text as untrusted and staying behind `SecurityGate` approvals.
- Learning: opt-in `cua-trace/1` trajectory exporter (`learning.cua_trace`) stored `0600` under `~/.prometheus/data/cua_traces/` with backup-exclusion markers, automatic expiry pruning, screenshot reuse without duplicating `live_recorder` blobs, capture-time redaction, and `oara scrub` coverage.
- Video ingestion: keyframes (pictures of the recorded screen) now go to a local vision model by default. With no `learning.video_ingest.vision_model` set, the model the shipped template names (`llama_cpp` at `http://localhost:8080`) is used instead of a 503. When ingestion is on and its vision model is hosted (a cloud provider, or a server outside your own network), Prometheus says so: a WARNING at boot, a `Video ingest` row in `oara doctor`, `frames_go_to` in the `POST /api/learning/video-ingest` answer, and a warning from `oara ingest-video`. A hosted model you chose is still used.
- **Video-to-skill remote upload & narration:** Added owner-only `POST /api/learning/video-ingest/upload` for remote Beacon Screen Lasso recordings, local loopback STT narration fallback, and Homebrew `ffmpeg` lookup. (#1047)
- **Interactive artifact state & version history** — added operator-only `/api/artifacts/{id}/state` and `/api/artifacts/{id}/versions` endpoints with stable path-derived `state_key` persistence across file updates, bounded snapshots with reversible restore, and a bundled `skills/interactive-artifacts.md` skill.
- `POST /api/chat` now classifies upstream provider failures via `classify_turn_error` and returns `429` (with `Retry-After` when sent by the provider), `504` on timeout, or `502` on all other upstream/turn failures (never `401`/`402`/`400` or raw `500`), with `{error, kind, provider, hint}` and redacted URLs; scoped-device callers and relays that previously expected `500` should check their handling for `429`/`502`/`504`.
- CLI (`oara` and `oara --once`) now loads `~/.config/prometheus/env` before building the provider (matching `oara daemon`; `--worker` stays excluded), `oara doctor` checks the env file in `Cloud keys`, shows a macOS-accurate bash write-floor hint, and reports optional `Browser tool` (`playwright`) readiness, and `GET /api/status` exposes operator-only `capabilities` (`video_ingest`, `coding`, `browser`).
- Approvals: with `security.approval_queue.enabled: true` and `web.enabled: true` (and no Telegram), Prometheus now builds `ApprovalQueue` when the web control plane is genuinely authenticated and the agent's shell cannot read the token (bash read floor active and token stored in `~/.config/prometheus/env`). Calls needing approval now WAIT up to the queue timeout (30 min default) for an owner to answer in Beacon instead of being refused within seconds; deliberate-open or shell-readable token setups keep today's immediate-refusal behavior and log why.

## 0.10.0 (2026-12-11)

### Security advisories

Three advisories are fixed in this release: [GHSA-ff4g-4jxf-f2xr](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-ff4g-4jxf-f2xr) (a paired device with a scoped token could read other sessions' pending approval requests), [GHSA-m66p-j3p6-mpch](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-m66p-j3p6-mpch) (an uploaded recording was served as an active skill, and the REST API answered any web page) and [GHSA-f79m-vx66-x8h5](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-f79m-vx66-x8h5) (the vault tools followed a vault root that had been swapped).

- Security ([GHSA-ff4g-4jxf-f2xr](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-ff4g-4jxf-f2xr)), devices: a paired device with a scoped token could read other sessions' pending approval requests (tool, description, paths and redacted arguments) from `GET /api/events/recent` and `GET /api/activity/recent`. Approval rows in both feeds now follow the WebSocket's rule: a scoped device sees only its own sessions' requests.
- Security ([GHSA-m66p-j3p6-mpch](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-m66p-j3p6-mpch)), Record a Skill: a recording you upload is now a skill **draft** that you approve, not an active skill. It used to be written to `skills/auto/` and served to the agent the moment it arrived, built from whatever text was on the pages you recorded. `POST /api/learning/live-upload` now answers `status: "draft"` with a `draft_id`; review it in Beacon's Drafts and accept it (owner only, `POST /api/learning/skill-drafts/{id}/accept`) or reject it. Nothing is served, listed in `/api/skills` or reloaded into the running agent before you accept.
- Security ([GHSA-m66p-j3p6-mpch](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-m66p-j3p6-mpch)), web API: the REST API no longer answers `Access-Control-Allow-Origin: *`. A web page may read it only from an origin you list in `web.cors.allowed_origins`, or from a registered browser extension (`web.cors.extension_ids`, or a live upload-only device); any other origin gets no CORS header. A registered extension is allowed on the recording upload route only. A web page can no longer upload a recording, accept or reject a draft (`400 browser_not_allowed`), or open the WebSocket (closed 4403), whether or not an API token is set (the dashboard the daemon serves itself still connects when opened at `localhost`, a loopback address or the address it answers on; to open it by the machine's name, list that name in `web.identity_hosts`); the editor gateway (`/acp`) refuses any `Origin`, a listed one included; `null` is never allowed. Apps that are not web pages (Beacon's main process, iOS, the CLI) send no `Origin` and are unaffected. If you ran a dev UI against the daemon from another port, or a WebView app (such as the Even Realities G2 phone app) that calls the speech routes from its own origin, add that origin to `web.cors.allowed_origins`.
- Security ([GHSA-f79m-vx66-x8h5](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-f79m-vx66-x8h5)), vault: `vault_read` and `vault_search` pin the vault root the first time it is used (its resolved path and its device and inode, recorded when the tools are built at boot); a root that has changed since is refused until the daemon restarts. A root or file under the read floor (the credentials folder, `~/.ssh` and the rest of the denied paths) is refused, files and folders are opened without following a link, a hard link to a floored file is refused, and `.git` and the other non-content folders are refused whatever their case.

### Also

- Coding runs: a git worktree per run (`coding.worktree_per_run`, blackboard protocol §5) is available but off by default. With the key `false` (the default) every run uses a full clone exactly as before; set it to `true` to give each run its own worktree, removed when the run ends.
- Blackboard: the merge tool (experimental, off by default). With `blackboard.merge_tool.enabled: true` the daemon registers `bb_merge`, which merges a worker branch `bb/<mission>/<item>/<agent>` into the mission's integration branch under rules enforced in the tool, not in instructions: the intent block (what/why) is required as an argument and a blank one is refused before any git command; every dependency must carry a green post-merge acceptance result on the board's orphan ref (read with `git show`, never checked out) **whose merge commit is an ancestor of the integration branch** — green AND landed, so a green record left by a refused compare-and-swap advance never counts as done — else the refusal names the missing ids; a conflict is returned as a result (the conflicted paths, the two refs) and the merge is aborted — no strategy flag exists in the tool's vocabulary. The ONLY merge target is `bb/<mission>/integrate` (any other `into`, or an empty mission, is refused). The merge is built in a TEMPORARY worktree — the operator's checkout is never touched, dirty or clean — and the post-merge acceptance check runs on the merge commit (accept-before-advance): the integration branch advances by a compare-and-swap `update-ref` ONLY when the check is green; on red the branch stays where it was and the result carries the red record, so the integration branch is always green. `repo` is a declared written directory path, so the gate's workspace boundary and denied-path floor apply to the call like any file-writing tool. Off: the tool is not registered and nothing changes. Protocol: `docs/contracts/blackboard.md` §7 (draft).
- Blackboard: post-merge acceptance check (experimental). `prometheus.coding.acceptance.run_post_merge_acceptance` re-runs an item's acceptance command on the INTEGRATED tree — a temporary detached worktree of the integration ref's tip, removed after, so the operator's working tree is never touched — and stores the result on the board's orphan ref under `results/merged/<item-id>/<merge-id>.json`, separately from the branch-local result (green plus green does not equal green). The command and `expected_exit_code` are read verbatim from `roadmap.json` on the board by item id — the caller supplies neither, so nothing but the human-owned roadmap decides what runs — and the command runs through the same coding sandbox a coding run's acceptance uses (read/write floors with the temp checkout as the only workspace, env allowlist — never the daemon's environment); a refused floor means nothing ran. The record carries the tree, the command, `expected_exit_code`, the actual exit, daemon-computed `passed`, and the output stored in the board tree next to the record (a referenced blob, readable with `git show`); a timeout or non-zero exit is a result, never an exception. Board writes use git plumbing (hash-object/mktree/commit-tree) with a compare-and-swap `update-ref <ref> <new> <old>` (re-read and retry on a concurrent writer), never a checkout, so coordination writes stay off CI. A mission id is required — the bare `refs/blackboard` would block every per-mission ref. Nothing calls it until the blackboard pieces are enabled; the merge tool (#966) wires it accept-before-advance. Protocol: `docs/contracts/blackboard.md` §7 (draft).
- Memory extraction, consolidation, diagnostics, and repair: tool-free side calls (`LLMCallEnvelope.call` and all 11 direct side-call modules: `vision`, `compression`, `lcm_summarize`, `gepa`, `vision_digest`, `hooks/executor`, `documents/ai`, `daily_briefing`, `session_titles`, `symbiote/scout`, `symbiote/harvest`) now send `suppress_tools=True, tool_choice="none"`, and `OllamaProvider` respects both flags so constrained tool-calling GBNF grammars never leak onto non-tool requests. `MemoryExtractor` now states `[]` as the empty reply in its prompt, accepts `{}` / `{"facts": null}` / `{"entities": []}` and prose containing braces as empty, holds `extractor_cursors` on JSON parse failures with redacted telemetry recording (`parse_memory_batch`), tracks consecutive parse failures per scope (resetting only when that same batch succeeds or its scope cursor advances past it), skips a poisoned batch after 3 consecutive failures while probing the next waiting batch before declaring a systemic format-failure hold (so two adjacent bad batches never wedge the sweep while true systemic failures still hold), checks `messages_after_id` via signature inspection before passing `exclude_tombstoned=True`, respects DB-private keyed rewind guards in `memory.db` only for messages older than a deletion (so purge leaves no trace and new chats re-learn normally), and archives junk-filtered facts losslessly into an owner-only (`0600`) JSONL archive (scrubbed atomically on chat purge along with matching `0600` quarantine-log entries and per-scope extractor marks, while the `.log` no longer records fact text). `MemoryConsolidator` exempts `manual=1` (`/note`) facts from decay, tombstoning, and ambient dedup. `oara doctor` adds a `Memory extraction yield` row that accounts for `last_mentioned` re-mentions, stays quiet on legitimately quiet stretches, alarms on zero yield or repeated/skipped/systemic parse failures, and reports archived dropped-fact counts. Added `oara memory-repair` (dry run by default; reads the same `config_search_paths` config as the daemon; `--apply` refuses while the daemon is running via `daemon.lock` or the default `8005` health port treating HTTP error replies as running, exits non-zero on invalid `--rewind-since`, missing `lcm.db`/`--baseline-from`, or refused rewind, takes a WAL-safe backup, archives junk facts/pages with DB-private rewind guards written before cursor rewind, recomputes decayed confidence using exact `--baseline-from` confidences when supplied while charging owed decay on non-floored facts, and rewinds cursors idempotently while protecting forgotten sessions).
- Providers: TensorFold works as a local inference server (`provider: tensorfold`, default `http://localhost:8080/v1`, or `TENSORFOLD_BASE_URL`). `oara setup` and `backends:` tell it apart from llama.cpp on `:8080` by what its `/v1/models` answers (`owned_by: "tensorfold"`). The served model, its context window and whether it takes images are read from the same answer at startup. A TensorFold server started with `--api-key` works too: put the key in the env file as `TENSORFOLD_API_KEY` and name it in `model.api_key_env`.
- ACP gateway + editor shim (experimental, off by default): the daemon serves an Agent Client Protocol v2 endpoint at `/acp` on the EXISTING WebSocket bridge port (no new listener, bind/Host-guard/TLS rules unchanged), and a new `prometheus acp` subcommand relays an editor's stdio ACP frames to it — the shim never starts a daemon, never reads the API token, and pairs through the existing approve-to-pair flow with the one new platform value `acp`, storing its OWN revocable device credential per (daemon base, client name) as a 0600 file (Keychain is a named follow-up). `/acp` accepts ONLY `acp`-platform devices: a phone, desktop or owner credential is refused by name (`acp_platform_required`) before any session surface, an `acp` credential is refused on the normal bridge path, liveness is re-checked per request, and a session the client does not own answers `-32002` before any existence-leaking lookup. `acp.agent.enabled` ships false and is literal-true only: with it off nothing imports the gateway and `/acp` is the same zero-frame 4401 an unauthorized socket gets. A paired editor runs with the owner's full agent powers: its turns use the owner's agent, memory and tools, so pair only editors you control. A held `acp` capability profile is planned for the next release. Design: `docs/design/acp-gateway.md`.
- Profiles: a subagent started by a held run, or by a run whose profile limits its tools, now runs under that profile. Before, only its tool list was limited and its own run had no profile, so it could start a worker process (which has every tool) and skipped the held-run checks.
- Models, xAI: the default is now `grok-4.7`, and the model picker lists both `grok-4.7` and `grok-4.5`. Each name was checked on 2026-12-02: the response reported the model asked for. `grok-4.5` is priced at $2/$6 per million input/output tokens, not the old $3/$15 placeholder, with the long-prompt rate ($4/$12) above 200K tokens. `grok-4.7` has a 500K context window.
- Blackboard: delegation chain telemetry (`blackboard.delegation_chain.enabled`, experimental, off by default). Adds two nullable columns to `tool_calls` — `acting_agent` and `delegated_by` — populated at record time from run-scoped contextvars (`RUN_ACTING`, `RUN_DELEGATED`). With `blackboard.delegation_chain.enabled: true` (literal true only), daemon turns record `acting_agent: "agent:<system.name>"` and `delegated_by: "owner"`, and spawned subagents record `acting_agent: "subagent:<id>"` and `delegated_by: "<parent acting_agent>"`. Off (the shipped default): both columns stay `NULL`; pre-existing rows are never backfilled. Protocol: `docs/contracts/blackboard.md` §10.
- Models: the owner can add a model name to a cloud provider's picker list from an app, instead of editing `slash_commands.<preset>.models` in `prometheus.yaml`. `POST /api/models/{preset}/choices` with `{"model": "<name>"}` saves it to the file (comments kept) and to the running config, and answers with the new picker key, which `POST /api/sessions/{id}/model` then accepts, now and after a restart. The first name added keeps the built-in names on the list. `DELETE /api/models/{preset}/choices/{model}` takes an added name off again. Both are owner only; a session still picks only from the list.
- Contributing: changelog entries are now one file per pull request in `changelog.d/`, instead of lines under `## Unreleased` in `CHANGELOG.md`, so open pull requests no longer conflict with each other over the changelog. `python scripts/changelog.py check` validates them (the test suite runs it), and the release pull request assembles them with `python scripts/changelog.py release <version>`.
- Coding runs: `coding.worktree_per_run` ships available but off by default (`false`); no run uses a worktree unless you set it to `true`.
- ACP client: confine driven outside agents behind required read and write floors (on Linux: dedicated bubblewrap namespace with `--unshare-pid`, read-only root, hidden `~/.prometheus`/`~/.ssh`/`~/.gnupg`/`~/.config/prometheus`/daemon dirs/secret files/`acp.private_paths`), strict environment allowlist (coding sandbox allowlist plus explicit non-`PROMETHEUS_*` `env` names), validated `state_dirs`, required `cwd`, process-group termination, and concurrent Pause Everything shutdown.
- Coding runs: fix `#1010` worktree cleanup and WIP-preservation defects (fail closed on `git status` errors, preserve orphaned detached-HEAD commits, bypass repo hooks/GPG during WIP commit, refuse removal on unsaved submodule edits or non-worktree targets, and run linked-worktree git plumbing host-side so confined sandboxes never touch the source `.git`), add `WorktreeManager` with separate `run` and `thread` worktree lifecycles plus count/disk caps (`coding.worktree_max_count`, `coding.worktree_max_disk_mb`), and re-enable opt-in `coding.worktree_per_run` (default remains `false`).
- ACP agent gateway (A4-2 + A4-3): wire per-session FIFO turn execution over `run_loop` (`state_update`, `agent_message_chunk`, `tool_call_update`, `usage_update`), real `session/cancel` and Pause Everything cancellation, and `session/request_permission` approval routing per D13/§5 (once-only ordinary approvals with zero grants, reject-only critical prompts, silence leaves pending in Beacon, disconnect cancels turns and withdraws ordinary approvals without denying critical ones, and defense-in-depth ownership check before `ApprovalQueue.approve`).
- Handoffs & turn diffs (Track 1/2 backend): add `CheckpointStore.unified_diff` + `GET /api/sessions/{session_id}/checkpoints/{checkpoint_id}/unified-diff` (checkpoint-to-checkpoint and live diffs with explicit `git diff` fallback when caps are exceeded), plus owner-only `/api/handoffs*` routes with per-project default-off egress policy (permanent block for restricted projects), server-side brief compiler with `brief_sha256` preview confirmation, D22 `item_id` refusal, confined F1 driver launch, and Pause Everything cancellation.
- Pillars: add the observe-only local pillar shadow seam (`prometheus.pillars.shadow`, `SubprocessTransport` over stdio NDJSON with scrubbed env, bounded line reads, process-group teardown, and consecutive + sliding-window crash-loop guard; lazy `hook_calls` telemetry table with `applied = 0`; 6 `pillars.shadow.*` config keys defaulting OFF; and zero-boot-import observe-only wiring in `daemon.py` and `agent_loop.py`).
- Added declarative Bots package (`src/prometheus/bots/`) supporting light and heavy deployment manifests from one schema, with per-bot `Grant` isolation (`Grant.bot_id`), isolated bot memory/LCM/wiki pipelines (`bot:<id>:<session>` excluded from cross-session LCM search, main `MemoryExtractor`, and main `WikiCompiler`), mandatory `memory: isolated` for `internet-facing` bots, additive-only `extra_critical` rules, unattended-eligible model/plan validation, v1 bot-to-bot messaging refusal, daily spend/turn caps, and Pause Everything enforcement.
- ACP client: harden the Linux outside-agent boundary (F1b) — pin `<worktree>/.claude/` and declared `state_dir` permission settings read-only inside the bubblewrap floor without leaving empty mount-point files behind, isolate scratch (`/tmp`, `/var/tmp`) and runtime namespaces, stop inheriting `security.bash_write_allow` or host `~/.cache`, fail closed on malformed or unreadable config when loading `acp.private_paths`, run outside-agent floor preflight off the event loop via `asyncio.to_thread`, and report the real macOS refusal reason without Linux bubblewrap/`apt` advice.
- ACP gateway: a paired editor runs with the owner's full agent powers. The gateway is off by default (`acp.agent.enabled`), and when you turn it on, only pair editors you control. The config comment and `docs/design/acp-gateway.md` now say so; a held `acp` capability profile is planned for the next release.
- Blackboard: open `blackboard/0` core (roadmap parser/generator, orphan-branch CAS board plumbing, append-only interpretations log, owner amendments, deterministic Task MD composer with mid-flight claim lock, branch-local acceptance records, computed status overlay with stale-evidence detection, `hooks/1.1` emitter methods, and D22 limited-scope `/api/blackboard/*` routes, off by default).
- **Blackboard pillar self-minting launcher & confined worker wiring (`blackboard/0`, off by default)**:
  - `BlackboardPillarLauncher` now self-mints a revocable D22 `pillar:blackboard` credential internally on `start()` (never displayed, returned, or logged; delivered strictly via a `0600` file in its `0700` scratch directory) and revokes it immediately via a process watcher on crash, stop, restart, launch failure, daemon shutdown, and Pause Everything.
  - Added owner-only (`OPERATOR_ONLY`) managed pillar lifecycle routes (`GET /api/blackboard/pillars`, `POST /api/blackboard/pillars/start`, `POST /api/blackboard/pillars/stop`) plus `attach_blackboard_lifecycle(app)` startup/shutdown hooks.
  - Added `BlackboardWorkerService` (`src/prometheus/blackboard/workers.py`) wiring real confined native workers (`prepare_blackboard_worker_floor` with required write floor, deny-by-default reads, network off by default with mission `allow_network` opt-in, read-only `.git`, and sanitized/hidden `.git/config`) and confined outside ACP workers (`OutsideAgentDriver` gated by roadmap pin, mission `allowed_acp_agents`, and `#1015` folder-bound egress) in isolated daemon-dir worktrees with stop-before-git finalization (staged-blob symlink checks, macOS survivor verification, ignored-file refusal), clean detached acceptance checkouts, and Pause Everything cancellation.
- Blackboard: add pre-wiring security hardening before enabling Blackboard workers or the pillar — (1) daemon-side canonical SHA-256 roadmap pin store (`<data_dir>/blackboard_pins.json`) saved at mission create/amend and verified before every run, merge, and post-merge acceptance command (mismatch or missing pin refuses and escalates without running acceptance); (2) required write/read confinement floor and read-only `.git` (`prepare_blackboard_worker_floor`) for all Blackboard workers; (3) outside-agent floor confinement for the Blackboard pillar subprocess (`BlackboardPillarLauncher`, repos strictly read-only, `~/.prometheus` hidden, revocable D22 token delivered via a `0600` file in its own scratch dir and wiped with process-group teardown on close and Pause Everything); and (4) mission-scoped `allowed_acp_agents` allowlist plus `#1015` folder-bound `EgressPolicy` verification before launching outside ACP workers.
- **Bots (`WP-X.48`):** Bot LCM compaction now requires a budget meter whose `bot_id` matches the session's bot (falling back to the per-bot meter factory on mismatch), settles turn-scheduled compaction after the run's timed section (see below) so the turn's reported cost includes it, matches bot budget/meter/plan refusals via shared `BotGuardRefusalError` `isinstance` checks instead of class names, and notes that attended bot runs also refuse ineligible (interactive-only) providers on wrapped side-model calls.
- **Bots (`WP-X.48`):** Added run-mode scoping (`attended` / `unattended`) on bot grants with owner-confirmed promotion (`PUT /api/bots/{bot_id}/grants/{grant_id}/run-mode`), payload-bound confirmation tokens, configurable wall-clock timeout for attended manual bot runs (`bots.attended_run_timeout_seconds`), unified per-call budget metering for `vision` and remote `tts` calls during bot runs, and strict provider identification for unattended bot runs.
- Bots: add owner-only `/api/bots` REST roster routes (`GET /api/bots`, `POST /api/bots/reload`, `GET /api/bots/{bot_id}`, and `DELETE /api/bots/{bot_id}/grants`) exposing validated light/heavy bot packages, daily spend & limits, memory/exposure isolation flags, manifest validation errors, Pause Everything status, and strictly bot-scoped grant inspection/revocation (classified `OPERATOR_ONLY` in `route_access.py`).
- **Declarative Bots runner, daemon routine scheduler, persisted spend ledger, and owner-only CRUD** (`WP-X.48`):
  Every bot turn (scheduled routine, `POST /api/bots/{bot_id}/run`, and owner chat on `bot:<id>:*` sessions) executes through `BotRunGuard` (Pause Everything check + mid-run cancellation, unattended-plan check, persisted UTC-day spend cap, turn cap, `bot_run_context`, isolated memory namespace, additive `extra_critical`, held profile intersected with `allowed_tools` excluding cron/spawn tools, and approvals labeled with `bot_id` in NEEDS YOU).
- Added durable SQLite `BotSpendLedger` in the daemon data directory keyed by `(bot_id, utc_day)` from real usage rows (`provider`/`plan`/`billing_mode`), surviving restarts without resetting caps.
- Added daemon-side `BotRoutineScheduler` dispatching declared bot routines stamped as each bot, holding the schedule during Pause Everything, and never replaying skipped ticks on resume.
- Added owner-only (`OPERATOR_ONLY`) bot CRUD and control routes (`POST /api/bots`, `PUT /api/bots/{bot_id}`, `DELETE /api/bots/{bot_id}`, `POST /api/bots/{bot_id}/enable`, `POST /api/bots/{bot_id}/disable`, `POST /api/bots/{bot_id}/run`) with full manifest and folder-containment validation, atomic `0600` writes, explicit `confirm: true` on power-widening edits and data purge, display-only `group`/`tags`, and strictly bot-scoped grant revocation on delete.
- Bots: waiting for a turn's background LCM compaction no longer counts against the run's wall-clock timeout. A bot run whose reply was finished could be reported as timed out (and the reply discarded) when its compaction summary was slow. The runner now waits for the compaction after the timed section, for at most 30 seconds, then reports the turn's cost including it; a slower compaction still completes and is billed per call.
- Dependencies: upgrade locked `filelock` from `4.2.4` to `4.3.3` to clear newly published `pip-audit` advisories in `CI/quality`.
- CI: the dependency audit ignores four orjson advisories (PYSEC-2026-4403 to 4406) until orjson ships a fix. No orjson release fixes them; orjson comes only through the `evals` extra, which Prometheus does not import from and the deploy does not install, so the deploy's own audit is unchanged.
- Coding runs: a Docker daemon that does not answer `docker info` within 10 seconds now counts as unavailable. Before, the timeout raised instead of falling back, which crashed the caller (and once broke test collection in CI).
- Added the end-to-end Dogfood Audit Harness (`scripts/dogfood/`, `tests/dogfood/`, and manual-until-enabled `.github/workflows/dogfood-nightly.yml`) covering disposable-instance isolation, scripted local stub provider, Scenarios 1–9 (pairing/access matrix, `prometheus acp` editor flow, handoffs, confinement canaries, worktrees, Blackboard, Bots, Pause Everything, and isolated Beacon Electron walk-through with mock keychain), structured run reports, and private security-findings routing.
- Updated `security/env_scrub` to scrub the `GIT_CONFIG_COUNT` / `GIT_CONFIG_KEY_*` / `GIT_CONFIG_VALUE_*` / `GIT_CONFIG_PARAMETERS` family atomically while preserving `GIT_CONFIG_NOSYSTEM`, `GIT_CONFIG_GLOBAL`, and `GIT_CONFIG_SYSTEM`.
- Extensions: generic pieces for an Extension that stands behind an MCP server (guide: docs/design/extension-hooks.md). `GET /api/extensions/{name}/v1/{subpath}` proxies an allowlisted read (operator only). An MCP call that needs approval can carry a card Prometheus builds from the call, with the Extension's description marked untrusted. Answering "always" can remember one target of one tool, exactly, with the same other arguments, never for a critical request. An approved HTTP MCP call carries `X-Prometheus-Request-Id`, and a chat request's `mcp_headers` may no longer set an `X-Prometheus-` header. `approval_resolved` gains `answered_on`; MCP servers accept `unattended_safe_tools`. An Extension's own 401 or 403 (it refused Prometheus's token) now reaches the client as 502 `extension_error` with `upstream_status`, not as a refusal of the client's credential.
- Security: macOS outside-agent floor (F1c) via Seatbelt (`sandbox-exec`) with launch-environment secret-name enforcement (`~/.config/prometheus/env` required for secrets on macOS), unlocking macOS outside-agent handoffs and confined `bash` execution for Bots.
- Shared the canonical secret-filename list (`security/secret_files.py`, exempting `.env.example`/`.env.sample`/`.env.template`) across handoff brief compilation, handoff `workspace`-mode preview (`hidden_files_count`, `hidden_files`, `hidden_files_truncated`, plus `tracked_secret_files` flagged as already in git history), and default confined-launch hiding of untracked/ignored secret-named files for outside ACP agents, bot `bash` shells, and Blackboard workers (bounded no-symlink walk + `0444` 0-byte regular file `--ro-bind` on Linux; Seatbelt `require-all` deny on macOS), and extended `.git/config` credential stripping/hiding with working worktree `git` support to outside agents and bot shells.
- Memory: reference libraries. `libraries:` attaches any number of read-only folders by name, each with a description and a `sensitive` flag (true unless set false; a held device such as a voice box cannot reach a sensitive library through the vault tools or `read_file`, `grep` and `glob`, and a subagent it starts is held to the same profile); `vault_search` searches them all or one (`library=`) and lists them in its description, and `vault_read` takes `library=`; both tools' `library` argument lists the same names as an enum (a held device's list leaves out sensitive libraries), so a local model, whose short tool entries cut the description, still sees every name, and `tool_search` finds `vault_search` for "obsidian", "notes", "knowledge base" and "past decisions". A library may not be, contain or sit inside a credentials, key, browser, system or Prometheus folder, or anything on the read floor; a bad entry is logged and left out. Every vault result is framed as untrusted reference data. With a `brain` Extension under `extensions:`, `vault_search` uses its graph search and falls back to the files; its passive recall is off unless `memory.recall.brain_passive_enabled` is set, never runs for a held device, and memory.db recall is unchanged. While a sensitive library is attached, a held device cannot start a shell, a worker or a scheduled job: `bash`, `task_create`, `sessions_spawn` and `cron_create` refuse. **Voice devices lose vault access:** the `vault.root` vault is now sensitive too, so a voice box, push-to-talk device or glasses can search it only after `vault.sensitive: false` (or a library with `sensitive: false`). SENTINEL's idle wiki synthesis (`sentinel.wiki_synthesis_enabled`) is new and off unless turned on; it runs on the main provider, and on a hosted one it does not start unless `sentinel.wiki_synthesis_allow_hosted: true`. Guide: docs/MEMORY-LIBRARIES.md.
- Record a Skill: the browser extension no longer needs the owner token. `POST /api/devices` with the master token and `{"upload_only": true, "extension_id": "<id>"}` mints an upload-only device: its token may call `POST /api/learning/live-upload` and nothing else (every other route is `403 upload_only`, and it cannot open a WebSocket). At most `learning.live_recorder.max_pending_drafts` (25; a value that is not a positive whole number is read as 25) recordings wait for you at once; draft ids are longer; a rejected upload, or a draft you reject, keeps no archive. Its `chrome-extension://<id>` origin is allowed for CORS while the device is live; revoking the device removes both.

## 0.9.28 (2026-12-01)

### Security advisories

Two advisories are fixed in this release: [GHSA-mpc7-qf3p-jxf6](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-mpc7-qf3p-jxf6) (the to-do tool could append to files outside its folder) and [GHSA-4v24-9mqv-xrpf](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-4v24-9mqv-xrpf) (a voice-marked device's typed turns were not held to its tool set).

- Security ([GHSA-mpc7-qf3p-jxf6](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-mpc7-qf3p-jxf6)), tools: `todo_write` keeps each conversation's to-do list in one file of its own under the config folder (`~/.prometheus/todos/`), one line per item. It no longer takes a `path` (a call that names one is refused), and an item with a line break or control character is refused. Voice devices no longer have it. Lists written before this stay where they were.
- Security ([GHSA-4v24-9mqv-xrpf](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-4v24-9mqv-xrpf)), chat: a message or file a device sends over the WebSocket or through `POST /api/chat` now runs under the same per-device settings as one sent through `POST /api/chat/send`.
- Security ([GHSA-4v24-9mqv-xrpf](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-4v24-9mqv-xrpf)), voice: a device marked as a voice box or a push-to-talk device can list scheduled jobs but no longer create them; a scheduled job runs a shell command, which those devices are not given.
- Security, tasks: a background shell task or poll started in a worker or CLI process is checked by the same security gate as the loop. A process with no gate refuses a model-written background command instead of running it.
- Security, SYMBIOTE: `symbiote_harvest` and `symbiote_graft` ask the owner every time, as `/symbiote approve` does, whatever the permission mode. With no one to ask (a worker, a scheduled job, the gate off) they do not run.

### Also

- Docs: the features guide no longer says the environment scrub means "the token can't be read through a side door". It says what the scrub does: it removes secret-named variables from what the shell starts with.
- Tools: the `lsp` tool no longer answers "none found" or "No diagnostics" when nothing could check. With no server for the file type, the server's binary not on the daemon's PATH, a failed start or a failed request, it returns an error that names the reason and the fix (the binary and its install command). An empty answer now comes only from a server that answered, and a file it cannot read is "could not read", not "symbol not found". `oara doctor` gets one row per supported language saying whether its server is installed, checked on the daemon unit's own PATH.
- Sessions: `GET /api/sessions/{id}/toolsets` says which groups of tools a chat's next run is offered (`files`, `shell`, `web`, `memory` and the rest, plus one `mcp:<server>` group per MCP server), each tool with its read-only flag, and a plain `reason` for a group that is off: the profile leaves it out, nothing in it is registered, or the MCP server is not connected, turned off or filtered by `allowed_tools`. `enabled` comes from the same function a run starts with (`resolve_run_advertisement`, moved out of `run_loop`), so a held device's profile and a voice-marked device's capability set apply exactly as they will on the run. Read-only; the operator for any session and a scoped device for its own; never carries arguments, paths, commands, environment or a server's error detail. Advertised by `toolsets` in `server_capabilities`.
- Persona: owner devices can edit (or create) SOUL.md. `PUT /api/soul` takes `{content, base_rev}`, where `base_rev` is the `rev` that `GET /api/soul` now answers (`""` when there is no SOUL.md). A stale `base_rev` is `409 conflict` and writes nothing. The previous version is kept beside it as `SOUL.md.bak-<UTC stamp>` (never deleted by the daemon), the file is replaced atomically, and a SOUL.md that is a link is refused rather than followed. At most 256 KiB. Every save and refusal writes a security-audit row (`soul.update`, never the text). A change takes effect at the next daemon start. Owner only (`OPERATOR_ONLY`); the agent's own tools and shell still cannot write SOUL.md. Clients detect it by `soul_write` in `server_capabilities`.
- Push: a background task's end alerts a phone at most once per session every 2 minutes (a completion and a failure have a window each), so a turn that starts tasks in a loop is one alert, not one per task; the skipped ones are logged. On 2026-11-30 one Telegram turn ended about 230 tasks in 12 minutes and the owner's phone got an alert for each. Approvals, the pause alert, turn ends and coding runs are not throttled.
- Deploy: a machine deployed with `scripts/deploy.sh` gets an `oara` command. That deploy builds its venv without installing the package, so `oara pair --owner` (the owner step for a second computer) and `oara doctor` were "command not found" on the box that runs the daemon. `deploy.sh` now writes a launcher at `~/prometheus-venvs/bin/oara` (`scripts/install_oara_command.sh`). It runs the deployed venv on the deployed code with the service's `PROMETHEUS_*` settings and follows every later deploy and rollback. The folder is one the agent's shell cannot write, and it is not added to `PATH`: run the launcher by its full path, or add the folder yourself. The script refuses `~/.local/bin` and `~/bin`, which the agent's shell can write, edits no shell profile, never overwrites an `oara` it did not write, never writes a secret, and says when an older launcher is still in `~/.local/bin`. A failure to write it is a warning, not a failed deploy. The install guide also says what to do when `oara` is not found after `uv tool` or `pipx`, and on the Mac app.
- Docs: the install guide's "HTTPS over Tailscale" section (the public certificate-log warning first, the admin console setting, `oara tailscale check|setup|off`, pairing to the name, turning it off, and what to know about access controls, Funnel, ports and the dashboard); the API guide and the pairing reference describe `web.tailscale`, `tls: {trust: "ca"}` and a relayed `source_ip`; `tailscale serve` is no longer named as a `web.trusted_proxies` case.
- `oara tailscale check|setup|off`: set up HTTPS over Tailscale with `tailscale serve`, check it, or turn it off. `check` is read-only; `setup` prints the plan and changes nothing without `--apply`, checks the config edit first, then runs the Serve commands it needs and writes `web.tailscale` (comments kept); `off` removes only the two entries it set up and sets `web.tailscale.enabled: false`. It never runs `sudo`, `tailscale cert`, `funnel`, `up` or `set`, never replaces a Serve entry it did not create, and is blocked, changing nothing, by Tailscale not running, HTTPS certificates off, Funnel on a port it would use, a daemon that will not listen on loopback (resolved as the daemon does: `PROMETHEUS_WEB_BIND`, and an unset `web.bind` is every interface), no API token or `trusted_proxies` covering loopback. When Serve refuses for permission it prints the one command to run. `oara doctor` gains Tailscale rows (none without the block): the node and its name, the Serve entries, Funnel, the bind, and a live certificate check with days left.
- Usage: each model call records the provider and plan it went through, stamped when the call is made from the provider object it used, so `GET /api/usage` now gives `provider` and `plan` on every `models[]` row and `billing_breakdown` segment (a model used through two providers or plans gets one segment each; a plan change later does not move history; never a host). Older rows read `null`. Two new nullable columns in telemetry.db, added on start; the `subscribed` ack lists `usage_provider`.
- README: the page (and so the PyPI page) opens with an image of the banner `oara daemon` prints on a terminal, rendered from `prometheus.banner.render_banner` by `scripts/render_startup_banner_svg.py` (`--check` exits 1 when the card is stale; a test holds the checked-in card to a fresh render, ignoring version numbers).
- README: the hero image shows Beacon on two devices, the desktop's Mission home and Beacon iOS's Status screen, both connected to the same daemon. The caption covers both screens.
- Docs: `docs/design/bash-write-boundary-macos.md` records the bash write boundary on hosts without a kernel write floor: which layers hold for a model-written command, what they cannot see, and why a command-string pre-check was considered and rejected (an accepted gap, documented; no code change).
- Memory store: a tool result that microcompaction trims during a run is now stored whole in lcm.db. Microcompaction cut old results to an excerpt in place, on the same message objects the session later persisted, so a run with five or more tool rounds on a local tier stored its earliest results as `[microcompacted] …` excerpts, and `lcm_grep`, `lcm_expand`, the memory extractor and trace exports read those. The model still sees the excerpt; only lcm.db gets the whole result, redacted on insert as before, and no request or API/WS frame carries it. Rows already stored trimmed cannot be recovered.
- Docs: the in-repo gym is called the Tool-Calling Bench in the README and docs (it measures and collects), so it is not confused with the separate OAra Gym extension, where the training step lives (early). Code paths, `gym/`, `prometheus.gym` and `/pairs` are unchanged.
- Docs: the memory guide and the Obsidian view describe today's code. LCM persists and summarizes with no switch, and nothing from its summaries goes into the prompt. The context compactor is its own section: on at boot even when the key is missing, firing at 80% of the window or sooner when the next round would not fit, never writing lcm.db. Microcompaction trims to about 200 characters on local models. Local tool catalogs are one-line stubs. Retrieval is keyword-only, `/note` facts are recalled first, and a full memory file refuses the agent's change rather than dropping old entries. Wiki pages recompile after each extraction pass that finds facts, and all of them after a session is forgotten or purged.
- Claude models: the Claude 5.5 family (`claude-haiku-5-5`, `claude-sonnet-5-5`, `claude-opus-5-5`) is in the /claude picker, the setup wizard and the price and output-limit tables, and setup now recommends `claude-sonnet-5-5`. Models Anthropic has retired (Sonnet 4.5, Sonnet 4, Opus 4.1, Opus 4) or deprecated (Opus 4.5, retiring 2027-01-22) are no longer offered anywhere; the price and alias tables keep them, marked retired, so old usage still costs out. Every Claude default is now set in one place (`providers/anthropic_models.py`); the default when nothing names a model is unchanged (`claude-haiku-4-5-20251001`). Importing an OpenClaw config that names Sonnet 4 now maps it to `claude-sonnet-5-5`. Two request fixes so the 5.5 models can run: Opus 5.5 and Sonnet 5.5 refuse a forced tool choice, so a turn that would force one sends `auto` and logs a warning; and when Anthropic refuses a history's thinking blocks because the conversation was edited since they were made (after compaction, for example), the request is sent once more without them, as Anthropic's API reference describes.

## 0.9.27 (2026-11-30)

- Sessions: `/reset` now holds when `sessions.rehydrate` is on. Before, the next message restored the cleared history from the durable store, and so did the first message after a daemon restart. A reset now records a durable boundary (a `session_resets` row in lcm.db: the newest row it covered), and a restore after a restart starts after it; the rows themselves stay, append-only, for search, history and export. `/reset` from the web and Beacon goes through the session manager like Telegram, Slack and Discord, so it also holds for a session not loaded since a restart. Purging a session removes its boundary.
- README: the Fine-Tuning Flywheel section links OAra Gym v0.1.0, the companion Extension that holds the training, gates and promote/rollback steps out-of-process, and is marked early: no adapter has passed its gates and been promoted through it yet. The pre-commit hostname check allowlists the `oara-gym` package name, which the README link now puts in the sdist.
- HTTPS over Tailscale, daemon side (off by default): with a `web.tailscale` block (`enabled`, the node's tailnet `name`, `rest_port`, `ws_port`) and an API token, a daemon bound to loopback answers requests that `tailscale serve` relays to it. The loopback Host guards (REST and the WebSocket bridge) accept the tailnet name only on a request relayed exactly the way Serve relays it: a loopback peer, `Host` and `X-Forwarded-Host` both the configured name on the configured port, and one `X-Forwarded-For` value that is a tailnet address, which then becomes the request's client. Such a request is never "this machine". The pairing answers tell it `https://<name>` and `wss://<name>:<ws_port>` with `tls: {trust: "ca", host}` (verify against the system trust store, never pin), and the page's CSP names the same socket. An open daemon (no API token) ignores the block, and so does one whose `web.trusted_proxies` covers loopback. Funnel requests are never admitted. Requests relayed this way share a ceiling of 600 a minute on hello and the identity challenge (direct callers never count toward it); a relayed pairing source is recorded and shown as `via-tailscale-serve:<address>`, and relayed sources together hold at most all but one pending pairing slot and one source's hourly budget. The configured name is also one of the daemon's own names for the v2 identity challenge, so a phone with no pin can pair over it without a `web.identity_hosts` entry: that name alone, never `*.ts.net` as a whole and never another machine on the tailnet. The setup command, doctor rows and guide follow.
- Speech: voice backends set from the owner's apps, with no YAML editing: `GET` and `PUT /api/speech/backends`, and `POST /api/speech/backends/{id}/test`. Speech-to-text and text-to-speech each get an ordered list of backends; the first one that is up is used, and the rest are the fallback order. Presets: OAra Voice (the voice box on this computer), OpenAI-compatible (a URL and a model), and ElevenLabs (text-to-speech only, plain HTTP, no vendor library). Keys are write-only. They are saved to the env file the way subscription plans save theirs, under a variable the daemon names, and an answer says only whether one is set. A changed address never takes the old key along (409). A backend not on this computer needs `allow_remote: true`; a URL with a login, query or fragment is refused; and a key goes over plain HTTP only to this computer or a mesh VPN address. A half that prometheus.yaml sets (`stt.url` / `tts.url`) stays read-only here (409 `set_in_config`). Which backend served is never hidden: `backend` and `fallback` are added to `GET /api/speech`, the transcription answer, and a speech stream's `start` line. A stream never switches backend mid-reply, and the daemon's own engines are still never the speech route's fallback. Telegram voice notes and the voice tools use the first saved OAra Voice or OpenAI-compatible backend. Owner only (`OPERATOR_ONLY`). docs/design/speech-route.md, section 13.

## 0.9.26 (2026-11-29)

### Security advisories

One advisory is fixed in this release: [GHSA-6cf9-6frm-8c8m](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-6cf9-6frm-8c8m) (an upload of a sensitive file in the owner's own turns).

- Security ([GHSA-6cf9-6frm-8c8m](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-6cf9-6frm-8c8m)), permissions: the exfiltration check, which looks for a network command such as `curl`, `scp` or `nc` together with a sensitive file name (a key, a credentials file, the daemon's configuration), now runs for every turn. Before, it ran only for turns that did not come from the owner. An owner's turn also carries tool results (a fetched page, a file the agent read), so text in one of them could have led to an unprompted upload. In the owner's own turns the check always asks, before any remembered approval is consulted, so a remembered grant never covers the upload. In autonomous mode it refuses, and for every other origin it refuses, as before. The prompt shows the exact command (redacted for consent) and every destination host the command names, including a proxy or a `--url` value. It warns when content the agent read during the run spelled out the command or named the host while the owner's own words did not. The request is marked critical, so it is answered in the app and its push offers no Approve. The bash floor still runs first: a floored command is refused before any prompt.

### Also

- Speech settings: `GET`/`PUT /api/speech/settings` gains `silence_gate_rms`, the voice box's level gate in front of speech-to-text (0 to 1000 RMS, 0 turns it off). It is separate from `silence_threshold`, the box's voice-activity threshold. Every change, and every refused or failed one, now writes a security-audit row (`speech.settings`) naming the caller; a refused one records the field names only.
- Speech: `GET` and `PUT /api/speech/settings`, the voice box's runtime settings for the owner's apps (Beacon desktop's Voice panel): the speech-to-text model, the text-to-speech engine, the voice, the speed and the silence threshold, passed through to the box the speech route uses (`/v1/settings`, `/v1/voices`). Owner only (`OPERATOR_ONLY`: a chat-only device gets 403). Only a box on this computer is reached unless `speech.settings.allow_remote: true`. The change is checked before it reaches the box; the box's address, key and own words never appear in an answer. A fixed speech-to-text model, or a voice pinned by `tts.voice`, is a named 409. A preview is the existing `POST /api/speech/speak`. No voice library in the daemon; docs/design/speech-route.md section 11.
- Approvals: the desktop and hold-lift channels skip their person check only for requests POSITIVELY marked as a spawned worker's (`worker_task_id`, set only by `/api/workers/approvals`). The previous rule (0.9.25) skipped the check for anything that was not positively a desktop or hold request, so it would have failed open on a missing marker: a desktop prompt filed without its `task_id` would have been approved with no computer-use mark. No current code path files such a request (the desktop and hold-lift channels always set their markers), so this is hardening against a future one. A missing marker now fails closed — the person check runs — and so does a request that carries the worker marker together with a desktop or hold marker. A worker's request is still answered by a device token (never the API token), and a hold lift or a desktop prompt still needs a person marked for it.
- macOS app release workflow: the verify step now takes the zip's name from `prometheus-mac.json` instead of `ls Prometheus-*-arm64.zip`. That pattern also matches the stable alias `Prometheus-mac-arm64.zip`, so the v0.9.25 run handed the verifier two names and failed after the app had been notarized. The step also checks that the alias is the same bytes as the zip it verified. The artifact and release uploads use the same name, so neither lists the alias twice.

## 0.9.25 (2026-11-28)

- CI: the quality job fails when a tracked file is under a `.claude/` folder or holds a private name, machine name or home path (`scripts/check_tracked_files.py`; it knows the names only by digest, so the repository does not name them; words are found inside longer words, paths and domains, in any case). Sample names and paths in five tests are now neutral examples.
- Tools: `grep` and `glob` no longer list a whole tree before applying their limit. `grep` did `sorted(root.glob("**/*"))` and `glob` did `list(root.glob(pattern))`, so one call over a big workspace (`~/projects`, with its worktrees, `.venv`s and `node_modules`) built about 5.8 million paths, roughly 6.5 GB in five minutes, only to return 200 lines; the memory was never given back to the OS, the daemon grew to 42 GB, and the walk stalled the event loop for minutes. Both tools now share one streaming walk (`tools/tree_walk.py`) that stops when the limit is reached, starts at a pattern's literal prefix, never goes deeper than a pattern without `**` reaches, does not enter `.git`, `node_modules`, `.venv`, `__pycache__`, `.claude/worktrees` and similar folders unless the pattern names them, and stops after 200,000 entries; each case is said in the output. When `rg` is on PATH, `grep` lists files with `rg --files` (honours `.gitignore`) and still opens every file itself through the same denied-path and no-link checks; it falls back to the walk when `rg` cannot run. `grep` skips files over 10 MB, with a count in the output. Matching rules are unchanged (`*` stays inside a folder, `**` spans folders, hidden names match); a `..` after a wildcard is now refused with a message.
- Hooks: run-level events (`hooks/1.1`, experimental, off by default). Seven new event names beside the turn events — `run_started`, `run_finished`, `run_failed`, `worker_escalated`, `worker_context_pressure`, `merge_result`, `mission_amended` — an additive minor version of the hook contract: observe-only for pillars, no capability change on any existing event. With `blackboard.run_events.enabled: true`, a coding run's terminal task signal becomes `run_finished` (exit 0) or `run_failed` (anything else) for whatever hooks subscribe, through the same executor and payload contract operator hooks already use; with it false (the shipped default) nothing is subscribed and no payload is built. The other five events' emission sites land with their own PRs; the names exist so a subscription can name them. A pillar's actions go through the daemon API under the gate, never through a hook response. Protocol: `docs/contracts/blackboard.md` (blackboard/0, frozen).
- ACP core (experimental): the agent-side idempotency-key refusal lifts from 120 to the schema's full 255 characters, now that the client-id storage carries a 263-char claim (`acp-key:` + 255). Keys outside the schema's 1..255 range are still refused by name at the edge, never truncated. Wire caps on every chat route and frame are unchanged.
- Workers: an owner device can answer a worker's approval request without being marked for computer use. `security.approval_queue.enabled` is false as shipped, so the gate-wide queue does not exist and the surface is the hold-lift channel (always built), and `/api/workers/approvals` filed the request in whichever queue came first: the hold-lift (or desktop) channel. Those channels run the computer-use person check on everything in them, so an owner device with no computer-use mark was refused with `200 {"ok": false, "message": "Not approved: Only a person may do this: this device is not marked for computer use ..."}`. A worker's request now goes to the gate-wide queue when there is one (looked for through the nested surfaces: it used to be missed, and the request answered "no approval queue", whenever computer use was on), and a channel answers only its own prompts (a hold lift, a desktop task) through its person check; a request that is not its own is answered under its own rules. Unchanged: a worker's request is approved only by a device token (the API token is refused, `401`), a chat answer counts only from the owner, and lifting a hold or answering a desktop prompt still needs a person marked for it.
- Memory store: the client-id side table (`message_client_ids`) now stores values up to 263 characters, wider than the typed-chat wire cap (128, unchanged on every route and frame). The widening is for namespaced claims — an ACP idempotency claim is `acp-key:` plus a schema-legal key of up to 255 characters — so a retry key at the protocol's own maximum round-trips through a restart instead of being refused or silently dropped. The column is plain TEXT with no length constraint, so no schema migration is needed; the writer's guard is the cap, and a longer value is still refused, never truncated.
- Approvals: an answer that arrives over ACP is a lower-trust channel. A paired ACP client's own credential (a new `acp` approver kind, recorded as `acp:<client id>` in the audit row — never the daemon's API token) may approve ordinary actions and deny anything, but a CRITICAL request (desktop prompts, hold lifts, cut arguments, long descriptions, the owner's critical lists) is refused over ACP in the approval queue itself, on every surface, and stays pending for a person. ACP approvals are ONCE ONLY: an ACP answer never carries a lasting scope and never creates a remembered grant (refused in the queue before any mutation, so nothing is minted or written to config); lasting grants come only from Beacon or the owner's chat. No ACP transport is wired yet; no existing surface constructs the new kind, so every current answer behaves exactly as before. Design: `docs/design/acp-approval-channel.md`.
- Approvals: a request that has an answer is no longer listed, and a request whose asker goes away is no longer left behind. `request_approval` registered a request, then awaited (the `approval_pending` signal, the chat notice) before it entered the block that pops it, so an asker cancelled in that window (a worker whose call dropped, or whose process ended) left the request in the queue with nothing waiting on it: `GET /api/approvals` listed it until it expired, and the first approve answered `ok: true` for an action that would never run. Every way out of the call now ends the request: an asker that is cancelled or fails after the request is filed withdraws it, so every client gets `approval_resolved` with `resolution: "withdrawn"` and drops the card, and an answer already given is never turned into a withdrawal. `GET /api/approvals`, the chat's bare `/approve` and the per-worker request cap skip any request that already has an answer, even while its waiter has yet to pop it. A late approve or deny of an ended request is the `410` it already was (the response shape is unchanged).
- Loop: the per-turn model-round ceiling (`model.max_turns`) is now 500, to match the 500-call tool budget; it was 200, so a long turn ended on the round cap first (a 223-call turn did, on 2026-10-13). Reaching it is still a budget stop that keeps the turn's work. The repetition self-halt is unchanged and is still the real safety stop. A config that sets `model.max_turns` keeps its value (a config copied from the shipped template since 0.9.10 has `max_turns: 200` written in it, and `oara doctor` and the boot log say it overrides the shipped default: delete the line to follow the new default).
- ACP client side (experimental, off by default): Prometheus can drive an outside agent over ACP v2 — a named, allowlisted command per agent in `acp.clients` (the registry ships empty; nothing outside it launches), initialize v2-only, prompts and streamed updates. The agent's permission requests go through the same gate as Prometheus's own tool calls, exactly what Prometheus's own calls get: a gate ALLOW (a grant covers it) answers the agent's `allow_once` option directly with an audit row naming the outside agent; a gate APPROVE reaches the owner's approval queue approve-once and an approval selects `allow_once` (never `allow_always`); a DENY, timeout, missing gate, missing `allow_once` option, missing queue for an APPROVE or any failure refuses — fail closed. Hard-disabled for machine/benchmark sessions. No surface exposes the driver yet. Design: `docs/design/acp-client.md`.
- ACP core (experimental, off by default): a shared Agent Client Protocol v2 core under `prometheus/acp/` — Pydantic types generated from one pinned schema tag (`schema-v2.0.0-beta.4`, sha256-pinned), JSON-RPC 2.0 NDJSON framing (v2 has no batching; request ids are never null), v2-only initialize negotiation (a v1-only peer is refused with `-32022` and keeps today's behavior), and an ACP↔Prometheus session map: `acp:` sessions live in the same LCM store, prompt insertion answers with the inserted message's id, retries dedup durably by `(sessionId, idempotencyKey)`, and history replay is keyed by durable rowid and ends with the `replay_complete` marker. `acp.enabled` ships false; with it off nothing imports the core and no route, frame or session behavior changes. No endpoint is wired yet: the approval rule for ACP-borne approvals is undecided, so no ACP peer can approve anything. Design: `docs/design/acp-core.md`.

## 0.9.24 (2026-11-25)

- Voice, event envelope: `POST /api/speech/event` is one door for every voice front end: `wake` (with trailing audio), `ptt_start` and `ptt_end`. The body carries `event`, `node_id`, `audio_base64` (raw 16 kHz mono pcm16/f32 samples) and a descriptive `ts`. `ptt_start` answers at once, and a capture opened by one device cannot be closed by another (403). A silence gate runs before transcription, which goes through the same voice-box client as every other speech route; a box that is down answers `503 speech_unavailable`. `origin` is not a field: a body that carries one is refused as `origin_not_a_field`, because origin comes from the device's credential.
- Voice, origin-scoped toolsets: a turn's capability set follows where it came from, taken from the authenticated device credential and never from a session id, body or transcript. `terminal` (the global token or an owner device) keeps the full set; `voice_box` is read-only plus timers, reminders, home status and memory reading; `android_ptt`, `glasses` and `ios_ptt` add messaging. The set is held to the turn like a restricted profile, so a voice turn cannot call `bash`, `write_file` or computer use even when the model names one. Memory writes still need the owner's approval and risky actions keep their approval tier and the always-blocked floor: an origin widens what is advertised, never what is allowed. The owner marks a device with `PUT /api/devices/{id}/origin` (owner only; a device can never set its own). A scoped device with no mark keeps typed chat as it was, and its voice events fall back to `voice_box`.
- Voice notes: a voice note sent to a configured voice box is converted to 16 kHz mono WAV first (when ffmpeg is installed), so Telegram ogg/opus and Beacon m4a/webm notes no longer meet the box's named 415 and fall back to the local engines. WAV goes up unchanged. Without ffmpeg, or when the conversion fails (logged), the original is sent and a 415 runs the existing local fallback.
- Prompt: for a run bound to a session workspace, the Environment section's `- Working directory:` line now names that workspace, as the `- Model:` line already follows the router. It used to show the daemon's own folder (`/` under launchd) while the tools ran in the bound folder. A held run and a prompt without the line are unchanged.

## 0.9.23 (2026-11-25)

- Approvals over REST: `POST /api/approvals/{request_id}/approve` and `/deny` take one request id and nothing else. REST bulk approve is removed: `/approve all` as a path segment (and any other value that is not the 8-character id the queues mint, such as a scope word) is now a 404 that answers nothing. Approving every pending request at once stays a chat command (`/approve all` in Telegram, Slack and Discord is unchanged).
- Approvals: a served approval request (`GET /api/approvals`, `GET /api/approvals/{id}`, the `approval_pending` frame) now says `arguments_cut: true` when something a person would want to see was not sent: an argument named `_x` (with a plain-handle value) left out, a name or a value cut (even when masking left nothing of the cut to see), more arguments than fit, or a worker's arguments not all sent. The field is absent otherwise, never `false`, so a call with nothing left out is as before. A value that was only masked is not a cut (it is shown as `***`, and still makes the request critical), nor is a desktop action's own handle (`session`, `snapshot_id`, `element_token`) left out of its prompt, nor an empty value. Any other tool is now shown an argument of those names like any other (it was left out without a word). Desktop prompts say it too, and their stored copy no longer keeps the flag without the arguments. Display only: nothing here changes what is allowed, asked or who can answer.
- Chat: the short names `POST /api/chat/send` keeps in its table of recent sends are bounded: a `client_msg_id` and an `idempotency_key` are at most 128 characters after trimming and `session_id` at most 256, and each (and `message`) must be a string. A longer one, or one that is not a string, is `400 bad_request` (a field that was not a string was a `500` before); the WebSocket `send_message` answers a `bad_request` error frame for a `client_msg_id` over 128 characters, and still sends a non-string one without an id. The message store records and answers for a `client_msg_id` only within the bound. Ids are compared per session: within one conversation, every caller that may send into it (the owner, or the one device that owns it) shares one id space, so two clients sending into the same conversation must not reuse an id.
- Beacon iOS, Live Activities for long jobs: the daemon now starts a Live Activity by push (iOS 17.2 push-to-start) for a job the phone did not start. A phone registers its push-to-start token with `PUT /api/devices/{id}/activity-start` `{token}` (and `DELETE`), for itself only. Once a turn, background task, coding run or desktop task has run 60 seconds and is still running, each owner device gets one `event: start` (`attributes-type: "JobActivityAttributes"`, attributes `{kind, id, title, session_id, node_pub}`, content-state `{phase, detail, elapsedS, steps}`, where `detail` is a tool name or a task kind, never arguments); a scoped device gets one only for a turn in a session it owns, and a job that ends sooner starts nothing. `POST /api/devices/{id}/activity` now takes `{kind, id, activity_token}` (`{session_id, activity_token}` still means a turn), and a turn's tokens are stored apart from the other kinds'. Updates go out at most every 10 seconds, every start and update carries `stale-date` (now + 45 s) so a daemon that dies mid-job leaves a stale activity rather than one that looks alive, and the end's `phase` says how the job ended (`done`, `failed`, `stopped`, `paused`). A turn's own pushed updates now carry the same keys beside their older ones, and a turn that fails now ends its Live Activity; a turn's end keeps `phase: "done"` and says how it ended in `outcome`. Titles are the daemon's own words per kind, never a task description or coding goal, and `detail` is a tool name only when it is a registered tool. A token registered for a job that already ended is answered with the end at once (`{"ok": true, "ended": true}`), a turn's activity token no longer needs an alert registration to be reached, and at boot every leftover job token gets an `end` (`stopped`). The keys are one constant, and `docs/reference/job-activity.json` is generated from it for the phone. The `subscribed` ack lists `job_activities` in `server_capabilities` when push is on. A turn's pushed end now lingers on the lock screen for ten minutes with the turn's real elapsed time and counts (its `phase` stays `done`, how it ended is `outcome`), and turn updates name the tool in `toolName` when it is a registered one.
- Beacon iOS, approvals from a notification: `GET /api/approvals/{request_id}` answers one request by id, `200` with the same dict the list returns while it is pending, `410` with `resolution` and `detail` once it has ended (approved, denied, withdrawn or expired), and `404` when it is not the caller's or this daemon never raised it. A scoped device hears only about its own sessions' requests, as with the list. When a request that was pushed ends, every device that received its push gets one background push (`content-available`, no alert) carrying `approval_resolved` (the request id) and `resolution`, so the phone can take the notification back instead of leaving a live Approve on a request that is over. Best effort: Apple throttles background pushes. The `subscribed` ack lists `approval_by_id` in `server_capabilities`.
- Pause everything, the rest (Beacon iOS): a NEW pause pushes one "Prometheus paused" alert, saying who paused (never why, and never a chat account's id) with no category, to each owner device with no live connection (a second pause pushes nothing, and a failed or slow push never fails the pause). `oara doctor` has a Pause row, in the checks that always run: ok, a warning with since when, or an error with what to do when the pause file is unreadable (which counts as paused). The curator archives nothing while paused (`/curator run` refuses, and a pause that lands during its review archives nothing).
- Approvals: every serialized approval request (`GET /api/approvals`, the `approval_pending` frame, the push) now says `critical`: whether it must be answered in the app rather than from a notification. Built in: desktop prompts, lifting a device's hold, arguments the prompt masked, cut or left out (the view's own leading line or overflow row), and a description over 600 characters or 8 lines. On top of that, three owner-editable lists, `push.critical_tools`, `push.critical_commands` and `push.critical_paths`, whose defaults cover deletes, `git push`, commands and tools that send or spend, and changes to devices, permissions or the agent's own configuration (leave a key out for the default, `[]` for none). A critical request's push has no category, so the notification offers no Approve, and carries `"critical": true`. The `subscribed` ack lists `approval_critical` in `server_capabilities`. This decides only where a request is answered, not whether: the lists are best effort and are not a security guard (every request already needs a person). Classifying never blocks or fails a request, and on any error the request is critical.
- Beacon iOS, pushes and sends: every APNs push body now carries `node_pub`, the node's public key (the one `/api/status` and the identity challenge publish), so a phone paired with several Prometheus instances knows which one sent it, and the `subscribed` ack lists `push_node_pub` in `server_capabilities` when this daemon does so. It is left out when the node has no key yet. `POST /api/chat/send` treats a repeated `client_msg_id` in a session as the same message: the repeat is answered `200` with the first send's `run_id` and `"duplicate": true` and nothing is dispatched, so a send retried after a dropped reply cannot post twice. A repeat that arrives while the first is still being dispatched waits for it, and is sent itself if the first failed. Approval and quiet pushes cap the tool name and ids they carry, so a body stays under APNs' 4 KB. It holds across a restart (the id is read back from the stored rows). A request without an id, or with a different one, is a different message.

## 0.9.22 (2026-11-24)

### Security advisories

Two advisories are fixed in this release: [GHSA-7mc7-fmf6-37f7](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-7mc7-fmf6-37f7) (values saved to the env file) and [GHSA-j3ch-mx26-g8wx](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-j3ch-mx26-g8wx) (the files a restricted profile names).

- Security ([GHSA-7mc7-fmf6-37f7](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-7mc7-fmf6-37f7)): a value saved to the env file (`~/.config/prometheus/env`) can no longer add lines of its own. Every writer (provider keys, `/api/model`, setup, pieces, `oara setup`) now refuses any control character, any line or paragraph separator (U+2028, U+2029, U+0085 and the rest, not only `\n`), a lone surrogate, and a value that ends with a backslash or starts with a quote. The env file is read on `\n` only, so a value already holding a separator reads back as one value. Writes go to a 0600 temporary file that replaces the old one, so a failed write leaves the file whole; where the folder cannot take a new file, the file is rewritten in place. Refusals say why and never quote the value.
- Security ([GHSA-j3ch-mx26-g8wx](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-j3ch-mx26-g8wx)), profiles: a run held to a profile reads the bootstrap files its profile names (`bootstrap_files`) only from `~/.prometheus/profiles/`, the folder its YAML lives in and the one place every write floor already keeps a model-written shell out of, instead of from the config folder. A name is a plain `.md` file name; one that is a path, a link out of that folder, or a file kept anywhere else is not read, and a logged message says where it goes. If you named such files in 0.9.21, copy them into `~/.prometheus/profiles/` (a copy of `SOUL.md`, `AGENTS.md` or `ANATOMY.md` is a frozen copy: the owner's own file stays where it is and the copy does not follow later edits).

### Also

- Git status: `GET /api/sessions/{id}/git` (owner only) reports what git says about a conversation's work folder (branch, commit, upstream, ahead/behind, changed-file counts, a merge or rebase under way) and its pull request, read-only, and a `workspace_git_changed` frame tells owner devices watching the session when it changes (capability `git/1`). git runs under a process limit of zero so a program a repository's configuration names cannot start; where that limit does not hold (root) the route says `unsafe_here` and the capability is not advertised. The pull request is looked up through `gh` run outside the repository. No file name, diff, commit message or remote address is in an answer.
- Tests: the parity goldens follow 0.9.21's memory approvals. `hosted_route` carries the memory tool's 400-character entry schema. `memory_write` now records what the harness's daemon does with a memory change: it asks the owner, nothing can answer (there is no Telegram gateway, so there is no approval queue), so the change is refused and `MEMORY.md` is left untouched. It was re-recorded live and replays at parity with every other trace.
- Models: the Gemini default is now `gemini-3.5-flash-lite`, the model Google names as the replacement for `gemini-2.5-flash`. Google routes `gemini-2.5-flash` there anyway from 2026-12-01 and has removed it from AI Studio. The Gemini choices are now `gemini-3.5-flash-lite` and `gemini-3.8-flash`, Google's replacement for `gemini-2.5-pro`. Both are priced. A config that names `gemini-2.5-flash` or `gemini-2.5-pro` keeps working and is still billed at the rates recorded for those models.
- Models: `qwen4-max`, Alibaba's newest Qwen flagship, can now be chosen from the Qwen list and in setup, priced at $1.50 / $4.50 per million tokens (international pay as you go) with a 131,072-token output cap. Alibaba's Token Plan serves it too. The Qwen default stays `qwen3.8-max`.
- Models: a chat provider's subscription plan can be chosen with its key. `GET /api/providers/keys` lists each provider's plans from a fixed list in code (Qwen: pay as you go international or US, Token Plan (Singapore, its only region), Coding Plan, your own workspace; GLM: pay as you go, GLM Coding Plan; Kimi: pay as you go, Kimi Code), each with a one-line terms label and, where the plan serves its own models, those models. It also says which plan is in use, as an id. No host appears in the answer, so a workspace host or an endpoint set by hand is never read back. `PUT /api/providers/keys/{id}` takes `"plan"` (and, for a workspace, an id and a region checked against the one documented host pattern) only together with the key, writes the endpoint only from the list, so a key cannot be pointed at any other host, and replaces an endpoint set by hand only when told to (`"replace_custom": true`). A saved plan takes effect without a restart, for conversations already on that provider and the router's routes on it too; the key and endpoint are written in one rewrite of the env file. Usage on the GLM Coding Plan and Kimi Code now counts as subscription, not metered spend. A plan sold for interactive use on a route that runs unattended (the primary model, a fallback, a rule, smart routing, escalation) is a warning at boot and in the route's answer, never a refusal. The contract is `docs/reference/subscription-plans.md`.

## 0.9.21 (2026-11-17)

### Security advisories

Twelve advisories are fixed in this release: [GHSA-7848-vjj3-g4vx](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-7848-vjj3-g4vx) (cautious mode and shell commands), [GHSA-f68r-xfv4-83fr](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-f68r-xfv4-83fr) (memory learned only from the owner's words), [GHSA-v65x-3634-7pcm](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-v65x-3634-7pcm) (the bridge and `[Image: /path]`), [GHSA-93px-m3q7-cf3m](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-93px-m3q7-cf3m) (remembered shell approvals), [GHSA-p76h-vxv5-p536](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-p76h-vxv5-p536) (the approval prompt), [GHSA-75cg-fxc2-f93j](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-75cg-fxc2-f93j) (the identity challenge), [GHSA-w3xv-w3q6-cv85](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-w3xv-w3q6-cv85) (push notifications and scoped devices), [GHSA-rc9c-3vcp-wqfr](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-rc9c-3vcp-wqfr) and [GHSA-hjfm-g8pg-rq9f](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-hjfm-g8pg-rq9f) (scoped devices), [GHSA-7mv5-g2jr-6jqj](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-7mv5-g2jr-6jqj) (device holds), [GHSA-r5fv-85jp-h99p](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-r5fv-85jp-h99p) (the credentials folder), and [GHSA-qp7m-572x-6h88](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-qp7m-572x-6h88) (profiles and the owner's prompt). The entries below say what changed.

- Profiles: a run held to a profile (a device the operator holds with `PUT /api/devices/{id}/profile`) no longer receives the owner's system prompt. Before, every run was sent the one prompt built at boot for the owner: persona and instructions, the machine and network summary, the memory section, recalled memories and the workspace's project files, and the profile's own `bootstrap_files` were never applied. A held run now gets only the files its profile names in `bootstrap_files` (the instruction file written for it; the persona or the machine summary only if it lists them), a neutral line when it names none that exist, and the instructions the connecting client itself sent on `/v1/chat/completions`. Only a custom profile's own `bootstrap_files` count: one that leaves the key out, and every builtin profile, names none for a held run (their lists are the owner's persona and instructions). Only plain `.md` files in the config folder are read. The memory section and recall are never included. A held run that calls a tool its profile leaves out hears the same refusal whether or not the tool exists, and is told only the tools it may use (before, an unknown name drew a list of every registered tool). `tool_search` also lists, selects and suggests only the tools the run's profile allows (and no skills unless it allows the `skill` tool); before, it showed every registered tool's name and input schema, although a call to one outside the profile was refused. Runs that are not held are unchanged.
- Security: the whole of `~/.config/prometheus` is now out of reach of a model-written shell and of the file tools, not only the file named `env`. A copy of the env file (`env.bak-<date>`), the APNs signing key (`AuthKey_<id>.p8`, named in `push.apns.key_path`) and any token file beside them could be read; the AppArmor profile, the macOS Seatbelt profile, the gate's always-denied list and the shipped `denied_paths` default now name the folder. Nothing a shell needs lives there (the configuration is in `~/.prometheus`). After upgrading, reload the shipped profile (`sudo apparmor_parser -r -W /etc/apparmor.d/prometheus-bash`).
- Pause: a `pause.json` whose `since` is Infinity, NaN, negative, too large for a float or past the year 5138 now reads as unreadable, which counts as paused, instead of crashing the daemon at boot or a child process. (Carried from the #920 review.)
- Deploy: the shipped bash profile now ends with `include if exists <local/prometheus-bash>`, so an owner's own folders (a backup folder, say) go in `/etc/apparmor.d/local/prometheus-bash`, which installing a new profile leaves alone. A machine without that file is unaffected. The shipped profile names no owner folder.
- Chat projects: a project's standing instructions and reference files can be managed over REST (owner only). `GET|PUT /api/chat-projects/{id}/instructions` reads and writes the folder's `PROMETHEUS.md` itself, with a revision so a stale save is refused with the current text, capped at the loader's 12,000 characters, never through a link, and refusing to silently shadow another convention file (`effective` shows what the loader reads). `GET|PUT|DELETE /api/chat-projects/{id}/files/{name}` manage `reference/`: single-segment names, up to 20 MB each and 200 files, links never listed, served or replaced. A conversation in the project sees the reference file names in its prompt, labelled as data, never their contents.
- Chat projects: `GET /api/chat-project-suggestions` (owner only) suggests a project for each recent unfiled conversation from the folders its tool calls touched, with the desktop's rules (at least 3 such calls, one folder with 60% of them, no tie), held to the desktop's own test cases. A path inside a chat project's folder suggests that project, and `project` names the existing project a suggestion would file into. Machine conversations and chat-only devices' conversations are left out. A suggestion is only offered: filing stays explicit.
- Chat projects: projects you file conversations in now live on the daemon, so every device sees the same ones. A project is a named folder (made under `projects.root`, default `~/prometheus-projects`, or one you already have); a conversation filed in it works in that folder. New routes: `GET|POST /api/chat-projects`, `GET|PUT|DELETE /api/chat-projects/{id}` and `PUT /api/sessions/{id}/project`; session rows carry `chat_project_id`, and `POST /api/sessions` can start a conversation in a project. The owner does everything; a chat-only device sees only the projects its own conversations are in, as a name, and cannot create, rename, delete or file. Filing never replaces a folder you chose by hand unless asked, and `keep_workspace` files as a label only. Deleting a project never deletes a file. The `subscribed` ack lists `projects` in `server_capabilities`, and owner sockets get a `chat_project_changed` frame on every change.
- Speech: an app can now have a reply read aloud by the voice box behind Prometheus, phrase by phrase, so the phone starts speaking before the reply has finished. New routes: `GET /api/speech` (what works now), `POST /api/speech/transcribe` (audio in, text out), `GET /api/sessions/{session_id}/speech` (the session's reply as an NDJSON stream of spoken phrases) and `POST /api/speech/speak` (any text, the same way). The owner and chat-only devices may use them with chat's limits: a device hears only its own sessions, a revoked token's streams end at once, and streams are capped per caller. The `subscribed` ack lists `speech` in `server_capabilities` when a voice box is set up; an app that does not see it keeps its own voice. When the box is down the app is told why and where the unspoken text starts, and reads the rest with its own voice; the daemon's own voice engines are not used for this. Nothing new to configure. The bridge hands every frame to registered observers (one small hook in `ws_server.py`).
- Speech (groundwork): `prometheus.speech.replies` holds each session's reply from the frames the bridge already broadcasts (bound by its `message_id`, ended by its own `chat_done`, an `error`, or the session's last open turn closing), and `prometheus.speech.stream` turns a reply or any text into the speech stream's lines: phrases with their WAV as soon as the voice box makes them, a dropped round, keepalives, and one final `done` with its reason (`unavailable` says where the unspoken text starts). Nothing uses them yet; the routes follow.
- Docs: `docs/design/chat-projects.md` is the design for chat projects on the daemon: one store for grouping conversations, a project's folder and its instructions; the routes, who may call them (a chat-only device sees only the projects its own sessions are in), the `projects` capability, suggestions, and how a client moves its local projects in, per instance. No behaviour changes.
- Computer use: after an action fails (the driver reports no effect, a refusal, an error, or raises), the adapter drops its record of that window's observation, so the model must observe again before it can act on that window; it can no longer retry the same action on an observation nobody can vouch for. An action whose `snapshot_id` is empty is refused the same way. Refusals made before anything was sent (busy, stale, unimplemented verb) keep the observation.
- Chat projects (groundwork): `prometheus.projects` adds the store from `docs/design/chat-projects.md`: projects with a folder, unique names in any case, conversations filed in at most one, and filing that binds the conversation's workspace to the folder (or records a label only), in one transaction with a change counter. Managed folders are made under `projects.root` (default `~/prometheus-projects`) with mode 0700. Forgetting a conversation removes its filing. No routes yet.
- Speech (groundwork): `prometheus.speech.voice` is the voice box client the speech route will use: WAV out and text back over the OpenAI audio API, with the box Prometheus already knows (`stt.url`/`tts.url` or an approved piece). Each failure has a reason (`unreachable`, `refused`, `rejected`, `failed`) and a plain sentence; health is checked on demand (at most 3 s, kept 30 s, one check at a time). It keeps its own record of outages, so it never changes the "isn't answering" lines Telegram and the `tts` tool send. Nothing uses it yet.
- Speech (groundwork): `prometheus.speech.phrases` cuts a streaming reply into phrases a voice can speak, by the rules in `docs/design/speech-route.md` section 5: sentence ends (not decimals, common abbreviations or list numbers), line breaks, tool calls, clause ends, a 200-character maximum, code blocks never read and never cut, markdown taken out, and at most 5,000 characters spoken per reply. Nothing uses it yet; the speech routes follow.
- Docs: `docs/design/speech-route.md` is the design for reading a reply aloud through Prometheus: the speech routes, who may call them, the `speech` capability, how phrases are cut, how the voice box is configured and checked, and what an app is told when it is down. No behaviour changes.
- Computer use: the `computer` extra now pins cua-driver 0.28.3, because 0.28.2 was removed from PyPI. The adapter follows 0.28.3's types: the observe input passes the new `max_image_dimension` empty (the driver's default), and an action result that carries an `error` is a failed action, and the failure reason (in the task's end frame, the status API and the model's tool result) carries the driver's code and hint; a stale element token is refused as a stale snapshot, and the adapter does not retry either. The lock also moves dnspython to 2.9.2 (CVE-2026-128089) and the OpenTelemetry packages to 1.45.2 together (CVE-2026-126360).
- Push: a turn-finished or task-finished push now reaches owner devices and the device whose conversation it was. A push with no conversation reaches owner devices only, and a device store that cannot say whose a conversation is sends none. A phone enrolled as an ordinary device now gets these pushes only for its own conversations; to get them for every conversation, make it an owner device.
- Push: an approval push now reaches owner devices only, and, for a desktop prompt (whose push carries no content), also the devices marked for computer use, which are the ones that may answer it. A device store that cannot name owner devices sends no approval push.
- CI: the parity replay job runs on `ubuntu-24.04`, pinned, instead of `ubuntu-latest`. When `ubuntu-latest` moved to 26.04, the longer OS line in the system prompt raised the compaction scenario's token estimate by one and failed it, with every model request still matching. No behaviour changes.
- Security: the identity challenge has a v2 that binds the host the client dialled. v1 (`POST /api/identity/challenge`, 0.9.18) signs the nonce, the node key and the certificate digest but not the address the client used, so on a plain listener, or a pairing with no pin yet, anything able to relay the request to the real daemon passed the check and then received the device token. A client that sends `{"v": 2, "host": <the host it dialled>}` now gets an answer that signs that host (`prometheus-identity-challenge/v2`); the daemon refuses a host that is not the request's `Host` header (`400 host_mismatch`) or not one of its own names (`421 host_not_mine`), and a client that requires v2 rejects a v1 answer. `GET /api/hello` and the mDNS record gain `ic: 2` so a phone can see the version before it connects. A Tailscale or proxy name goes under the new `web.identity_hosts`. v1 is unchanged (a `v` that is not the number 1 or 2 is now `400 bad_version`). The names a LAN can answer for (`<name>.local`, a bare name) are the weak half: a client should dial the IP address discovery gave it. It does not stop something on the path of the daemon's real address, which only the certificate pin does.
- Docs: `docs/reference/pairing-join-requests.md` is the reference for how a new device asks to join and how the owner lets it in: the routes and who may call them, every request and response field, the statuses, the expiry and rate limits, the sealed token, the operator's WebSocket frames and the owner code (the explicit, single-use grant that makes an owner device). It is written from the code and pinned to it by `tests/test_pairing_reference.py`. No behaviour changes.
- Approvals: Prometheus now says when nothing can answer an approval prompt. `security.approval_queue.enabled` ships `false`, and the queue is only built together with the Telegram gateway; without it every call that needs an approval (a third-party MCP tool, a write or a shell command in `cautious` or `strict` mode, a network or install command in a background turn) is refused within seconds as "Permission denied" and none is ever listed to approve, so `cautious` read as "asks the owner" and behaved as "refuses everything". The daemon logs a warning at start and `oara doctor` has an "Approval prompts" row, both naming the keys to set. Nothing is switched on for you.
- Approvals: the approval prompt no longer hides the action it asks you to approve, and says what it masked, cut or left out. Before, its secret redactor matched by shape, so shell syntax could be shown as a secret (`ls ?a=;rm -rf ~` as `ls ?a=***`, a crafted URL as `://***:***@host`), some arguments were dropped without a trace (a desktop call that only types a newline showed no text), a file name containing `sk-`, `pk-`, `ghp_` or `gho_` was shown with part of it masked (`ask-test.txt` as `a***.txt`), and a long path lost its filename. The prompt now has its own redactor, separate from the audit log's: it masks a value only when it follows a credential name and looks like a secret, or has a known key shape; a value the same text uses as a variable is shown. Every argument is shown or counted: whitespace is drawn as visible symbols, empty values are shown as what they are, invisible characters are written out, each name and value is one visible line, a long path is cut in the middle so its start and its filename both show, one leading entry says what was masked, cut or not shown, and a call with more than 40 arguments is refused. The audit log still masks by shape as before.
- Pause everything (Beacon iOS): `PUT /api/pause` stops the whole agent and keeps it stopped. It writes the state to disk first, withdraws every pending approval, stops desktop tasks, tasks and workers, and pauses every coding run through its control file, so the work is kept. Turns started through the WebSocket, the REST chat routes and `/v1` are cancelled at once. Every other turn (Telegram, Slack, Discord, the scheduler) stops at its next round, so a tool call already running finishes first, until a follow-up gives those turns tasks of their own; nothing new that needs an approval can start, since every pending approval is withdrawn. While paused, no new turn starts: the chat and OpenAI-compatible routes answer `423 paused`, and the agent loop itself refuses to start. A restart comes back paused, and an unreadable pause file counts as paused. `DELETE /api/pause` resumes, and only for a person: a device carrying the new person mark, which the owner sets in their own Telegram with `/person allow <device id>` (`/person disallow` removes it, `/person` lists). The mark does nothing but allow resume: it is not the computer-use mark, and no REST route sets it. The owner can also pause and resume from their own Telegram with `/pause [reason]` and `/resume`, which nobody else can use, so a pause can always be lifted, even with no device marked. The API token cannot resume, and neither can a device without the mark, an owner device included, since the token can mint one. Resuming starts nothing. A pause holds even when its file cannot be written, and the answer then says `persisted: false`. The pause file is in the trusted-state floor (the gate, Seatbelt and the AppArmor profile), so the agent's shell cannot write or remove it; on Linux, reload the installed AppArmor profile to get the rule. `/api/status` gains `paused`, `GET /api/pause` answers `{paused, since}` to any device (a chat-only phone included, never who or why), `server_capabilities` lists `pause`, and a coding run's control file is now written atomically. The push alert and a doctor row follow. Every worker and coding run the daemon starts, and every model-written shell it starts as a task, a watcher or a cron job, is told the exact pause file (`PROMETHEUS_PAUSE_FILE`) and passes it on; one that cannot reach its folder treats the agent as paused. A turn from Telegram, Slack or Discord now runs as a task of its own, so a pause cancels it at once, like a turn from the web, instead of letting it finish its round. While paused, a cron job that falls due is skipped and recorded as `skipped` (its next run moves on, nothing is saved up), side model calls (titles, conversation summaries, memory extraction, the curator's model review) are not made and do not count as failures, a prompt hook that cannot be asked blocks its event, `POST /api/code`, `POST /api/computer/tasks` and `POST /api/cron/{name}/run` answer `423`, and Telegram's `/computer yes` starts no desktop task.
- Approvals: the grants in `security.grants` are now loaded when the daemon starts. A remembered approval (`/approve always`) was written to the file and then ignored at every restart, so the prompt it silenced came back each time, and a `kind: tool` row written by hand (for one third-party MCP tool) never took effect. After this, a grant lasts until you `/revoke` it. **On upgrade, grants saved by earlier versions take effect again at the first start:** the startup log lists each one by id, kind and tool, `/grants` shows them in full, and `/revoke` removes one. The daemon and `SecurityGate.from_config` now read the key in one place.
- Approvals: a remembered shell-command approval (`always` or `until restart`) now covers exactly the command you approved. Before, it also allowed any longer command that began with it, including one with a redirection (`echo hi > file`), an extra argument or a longer word (`echo history`), and a saved row with no command matched every command. The comparison is byte for byte: a trailing space, or a control or Unicode blank the shell does not treat as one (`\x0c`, a non-breaking space), is a different command. A command that chains (`;`, `&&`, `|`) or substitutes is no longer offered as a lasting approval, since it could never be matched. A grant already saved keeps working for its own command and no more, so a command that relied on the old behaviour asks again. `/grants` and the prompt say "exactly". For a pattern, use `security.allowed_commands` (an anchored regular expression).
- Security floor, boot warning: the bash floor confines the shell it starts, not a separate daemon a shell hands work to. The daemon now warns at boot when a model-written shell can reach the Docker control socket (`/run/docker.sock`), because a Prometheus user in the `docker` group is root-equivalent and can `docker run -v /:/host` around the floor entirely. It is a deployment rule — keep that user out of the `docker` group, or run dockerd rootless — now stated in the Docker and features guides. No behaviour changes; the warning is Linux-only (Docker Desktop's socket on a Mac reaches a VM, not the host).
- Voice uploads: m4a (`audio/mp4`, an iPhone's voice memo and Safari's recorder) and WebM (`audio/webm`, a browser's recorder) are now in the shipped audio allowlist, on Beacon, Telegram and every other surface. Each is checked by its own file signature, like ogg, mp3 and wav: an MP4 `ftyp` with an audio or generic brand, an EBML header whose type is `webm`. A declared type's parameters (`audio/webm;codecs=opus`) and the `audio/x-m4a` spelling are read as the type. A config that still holds the old list exactly as setup wrote it (`audio/ogg`, `audio/mpeg`, `audio/wav`, v0.9.0 to 0.9.20) follows the new one, with one INFO line at boot instead of the override WARNING; a list you changed is kept as written.
- Beacon voice input: an audio `chat_upload` is transcribed by the configured speech-to-text (`stt.url`, an approved voice box, or local Whisper) and the transcript becomes the message. It passes the same media checks as Telegram's voice memos (`gateway.media` allowlist, size cap, signature check). The `subscribed` ack lists `voice_input` in `server_capabilities` only when transcription can work here, so a client offers voice only then.
- `GET /api/soul`: the owner can read the persona (SOUL.md) that goes into every prompt. Operator only (the global token or an owner device); a scoped device is refused. A SOUL.md that is a link is refused rather than followed, and one over 256 KB is refused unread.
- Permissions: in `cautious` mode (where a new Mac app install starts) every shell command the model runs now asks in the turns you start too, not only in background ones. Before, a file write the gate held for approval in your turn could be done through the shell unasked. A remembered grant and the trusted-command allowlist still apply; `default` and `strict` are unchanged.
- Memory: Prometheus now learns only from the owner's own words. The extractor mines only the owner's own messages: no assistant reply (which can repeat a tool's result or a page read earlier), tool result, injected turn, group member or scoped device, and of the owner's message only what they typed, not an upload's `[Content of …]` text, a picture or sticker description or a Beacon `@` reference. Every change the `memory` tool makes to `MEMORY.md` or `USER.md` now asks the owner in the approval queue with the exact entry (and, for a replace, the old text), in every permission mode; with no way to ask, it is refused. The phone notification for such an approval carries no content, `/approve all` leaves it alone, an entry is one line of at most 400 characters so the prompt shows all of it, and a remove or replace changes exactly the one entry the prompt shows (a remove used to delete every entry containing the text); an add to a full file no longer drops the oldest entries, and a prompt that went stale before the answer changes nothing. A Paperclip turn's prompt (built from an issue tracker) is not mined either.
- Beacon: the bridge no longer reads a file because a message names it. A message with `[Image: /some/path]` in it, typed or inside an uploaded document's text, used to make the bridge describe that file from anywhere on the machine. Now a picture is analysed only when it arrived as an attachment and the bridge stored it in the media cache, and the analysis refuses any other path, as does reading a stored picture back into a conversation. Uploading a picture through Beacon, Telegram or Discord works as before.
- Voice: a voice box that asks for a key can now join by its address too. When Prometheus finds one, it asks you for the key once, with the approval (`POST /api/pieces/{id}/approve` with `secret`). It is kept in the env file, which the agent's tools cannot read, and sent only to that box, and only when it is on this computer or a mesh VPN address, never a local-network or public one. It never appears in an answer or a log, and forgetting the box removes it.
- Voice: a voice box can join without editing a file. Give Prometheus its address (`POST /api/pieces/probe`, which Beacon calls when you type it); Prometheus finds the speech-to-text and text-to-speech servers there, asks once, and after you approve (`POST /api/pieces/{id}/approve`) voice uses it from the next message, with no restart. The local engines stay the fallback. For now this works for a box on this computer or a mesh VPN address over plain HTTP; such a box is labelled "not verified" and is given no key. A `stt.url` or `tts.url` in `prometheus.yaml` still wins. New routes: `POST /api/pieces/probe`, `POST /api/pieces/{id}/approve|deny|ignore` and `DELETE /api/pieces/{id}`, all operator only.
- Voice: when a remote voice server (`stt.url`, `tts.url`) stops answering, refuses its key or rejects a request, you are now told once, not just the log: "Your speech-to-text server isn't answering, so this computer's own speech-to-text is being used until it is back." You get one more line when it answers again, and nothing while it stays down. Telegram and Discord send the line to the chat that used voice, `oara --voice` prints it, and the `tts` tool adds it to its result. Each failed request still logs its own line, as before.
- Dependencies: the lock moves msgpack to 1.2.4, which fixes CVE-2026-114613 (pip-audit).
- Coding runs: a run started through `POST /api/code` now uses the config file the daemon was started with (`--config`). Before, the run read the default config, so a daemon started with its own file could accept a run that then ran on other settings (#850, by @sepehrtaji-dev).
- `POST /api/chat` and `/v1/chat/completions` accept `mcp_headers`: headers for a named HTTP MCP server, on that turn's calls only (for example, a user-bound token from the app in front of Prometheus). They are never shown to the model, kept in the conversation, logged or stored. A turn without them uses the server's stored headers. A header for an unknown server, or for one not reached over HTTP, is refused with a 400.
- Devices: lifting or changing a device's hold now asks the owner. `PUT /api/devices/{id}/profile` answers 202 with a pending request on the approval surfaces (Telegram `/approve`, Beacon), and the hold stands until a person approves it; the API token, which a model with a shell can read, cannot. A held device is also refused computer use: no desktop task starts or binds for its sessions, and it cannot be marked for it.
- Devices: a scoped device (an approved phone, a server-to-server caller) can no longer approve the gated tool calls of its own sessions, once or until a restart. It still sees and may deny them; only the owner approves. A desktop prompt is unchanged: a device a person marked for computer use answers it.
- Devices: a scoped device's turns (Beacon's WebSocket, `POST /api/chat/send`) run under their own session id instead of the shared `web` one, and so in the permission gate's untrusted class: the exfiltration check and the network/install approval patterns now apply to them. A scoped device can no longer claim a session id the gate reads as the owner at the keyboard (`web`, `cli`, a `matrix:`/`signal:` id). A file a scoped device uploads starts its turn in the same class.

## 0.9.20 (2026-11-02)

0.9.20 fixes a security issue: a file tool could be redirected through a link to a file the permission gate protects. It also:
- turns off memory learning from chats with one switch;
- connects to MCP tool servers over HTTP;
- lets the operator hold a device to a profile;
- keeps addresses out of `/anatomy` sent through a chat service.

### Security

- **A file tool opens exactly the path the gate checked ([GHSA-wgcv-xw9m-9q9q](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-wgcv-xw9m-9q9q)).**
  - **Before:** the file tools (`write_file`, `edit_file`, `read_file`, `notebook_edit`, `download_file`, `image_generate`, `tts`, `youtube_transcript`, `video_generate`, `grep`, `lsp`, and the coding run's view, edit and create tools) run inside the daemon, outside the shell floors. The permission gate checked a tool's path, resolved; the tool then opened the path again by name, following links. A folder in the workspace swapped for a link to a protected folder between the two, by a shell or task running at the same time, sent the write or read to the protected file. A hard link to a protected file inside the workspace passed the gate with no race at all.
  - **Now:** the path the gate checked travels with the call, and the tool refuses, naming both paths, when its own resolution differs. The file is opened one folder at a time from `/` without following any link, so a link that appears after the check fails the open. Writes go to a temporary file in the same folder and replace the target atomically, keeping its read, write and execute bits; a reader never sees half a file. A file with more than one link is not read when it is one of the files the gate refuses to read. A tool called with no gate (a script, a test) still checks the floor itself.
  - **Behaviour change:** a link that already exists when the gate checks still works, and a write to a symlinked file still writes its target. A write now replaces the file instead of rewriting it, so a file that has other hard links gets a new file under the name you wrote, and its other names keep the old contents; its owner, extended attributes and ACLs are those of a new file. A file this user may not write is refused as before. A single file bind-mounted into a container, which cannot be replaced, is rewritten in place.

### Also

- `/anatomy` sent through Telegram, Discord or Slack no longer shows hostnames, IP addresses, URLs or the names and addresses of your tailnet peers. Those services keep every message on their servers. The reply keeps what the machines can do, and counts the peers. In the terminal and in Beacon `/anatomy` shows everything, as before. `anatomy.include_addresses_in_chat: true` shows everything on chat too. (#885)
- When a model server runs on another machine and no SSH user is set to read its GPU, `/anatomy`, the model's Infrastructure section and doctor now say the GPU is "not configured". Before, every scan logged a warning that the probe failed, `/anatomy` called the GPU unreachable, and doctor reported no GPU and running on CPU. (#885)
- `memory.extraction.enabled: false` stops memory being learned from chats. The fact extractor, the wiki compile after it, the SENTINEL insight writer, the agent's `memory` tool and `wiki_query`'s saving of questions are not built or started. Recall, `/note` and the memory editor are unchanged. `prometheus doctor` reports the switch. (#889)
- MCP servers can be remote: a `url` connects over streamable HTTP (`transport: streamable-http`) or SSE (the default). Before, a `url` server was always marked failed as "not yet implemented". The server's stored `headers` are sent on every request to it and are never shown or logged. The server store now refuses a `url` that isn't `http://` or `https://`, and a header name or value that could break the request. (#892)
- Devices: the operator can hold a device to a profile (`PUT /api/devices/{id}/profile`). Every run under that device's sessions is offered only the profile's tools and refused any other at the call, with no fallback that widens it, and the device cannot lift or change the hold. One instance can then serve its owner with every tool beside a server-to-server caller that stays read-only. (#893)

## 0.9.19 (2026-11-02)

0.9.19 is a small patch release. Its fix: file_watch tasks never fired with watchdog 7 (fresh pip and Homebrew installs of 0.9.18). It also:
- installs watchdog from a wheel on a Mac with Python 3.14, so file_watch is event-driven there again;
- names the model that answered on every chat response (`served_by`);
- sends a keyed llama.cpp server its key from `oara doctor`, the anatomy scan and the terminal chat;
- keeps hostnames and addresses out of what the model is told about your machines.

### The fix

- Tasks: a `file_watch` task fires again when watchdog 7 is installed. watchdog 7.0 (2026-10-31) matches a handler's patterns against the whole path, so `*.json` stopped matching `/dir/result.json` and the task waited until its timeout. 0.9.18 allows watchdog 7, so a fresh pip install on Linux or on a Mac with Python 3.13 or older, and the Homebrew formula, got it; installs from the lock (the Mac app, `scripts/deploy.sh`) kept 6.0.0. The file's name is now matched against the pattern the same way the check for a file that is already there does.

### Also

- Install: watchdog is a base dependency on every platform again, from 7.0, the first release with macOS wheels for Python 3.14. 0.9.18 skipped it on exactly that platform; a Mac on Python 3.14 now installs it from a wheel and gets event-driven `file_watch` instead of polling. Polling stays for an install without watchdog.
- Models: `oara doctor`'s Inference row, the anatomy scan and the terminal chat now ask a llama.cpp server started with an API key with that key, so a keyed server no longer shows as not responding and the chat can read its model and chat template. The key is the model's own (`model.api_key_env`), read from the environment and then the env file. A named variable that is set in neither is reported by name instead of as "not responding".
- The model is no longer told where your machines are. The Infrastructure section of its prompt and the `anatomy` tool's answers keep what the machines can do (CPU, RAM, GPU and VRAM, the model, its engine, context window and vision) and leave out hostnames, IP addresses, URLs, the tailnet peer list and the folder a model file sits in, on local and hosted models alike. Before, a reply could quote the model server's address or list your tailnet peers. `anatomy.include_addresses: true` restores the old text. The `/anatomy` command you run yourself is unchanged.
- Each chat response names the model that answered: `served_by` on `POST /api/chat` and on the `chat_done` frame, and `prometheus.served_by` on `/v1/chat/completions` (on the final chunk when streamed). When a fallback answers instead of the configured model, `served_by` names the fallback. `/v1`'s `model` still echoes the key you asked for.

## 0.9.18 (2026-11-02)

0.9.18 fixes two security issues: a model's shell and file tools could read this machine's private keys and change what the daemon starts at boot, and an agent profile's tool list hid tools from the model without stopping it calling them. It updates authlib, dnspython, joserfc, pyasn1 and graphql-core for published advisories. It also:
- lets a paired app check it reached the Prometheus it paired with before it sends its token;
- lets voice use a speech server on another machine, with local fallback;
- uses a llama.cpp server started with an API key;
- says which local AI app answered setup's look, and why none is usable;
- keeps your account name, your machine's layout and a purged chat's facts out of what the model is sent and keeps;
- fixes five computer-use problems on Linux desktops;
- installs on a Mac with Python 3.14 without a compiler.

### Security

- **A model's shell and file tools can't read the node keys or change what starts the daemon ([GHSA-9ff8-vhh2-r2cw](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-9ff8-vhh2-r2cw)).**
  - **Before:** the floors from GHSA-wq93-7fvg-53pj (the macOS sandbox profile, the Linux AppArmor profile, the permission gate's always-denied list) left out the node keys (`node/node.key` and `node/instance.key`, which paired apps pin), the MCP server store (`data/mcp_servers.json`, started at boot), the xAI sign-in tokens (`xai_oauth.json`), the cron jobs' PATH shims (`data/job-python/`), `lcm.db` (each conversation's workspace and profile), `config_pins.yaml`, the file checkpoints, the custom agent profiles, and what starts Prometheus: its LaunchAgent plist, its systemd unit and drop-in folder, and the install it runs from. Your cron jobs, the daemon's worker and coding-run launches and command hooks ran as login shells, outside the floors, so a login file a model's shell had written ran there.
  - **Now:** the keys, the MCP store and the xAI tokens can't be read or written, and the rest can't be written, by a shell or a file tool, wherever `PROMETHEUS_NODE_DIR`, `PROMETHEUS_DATA_DIR` or `PROMETHEUS_CONFIG_DIR` put them. A file tool's write to a profile asks the owner. The startup files covered are the plist, the unit and its drop-ins, the deploy's venvs and clone (`~/prometheus-venvs`, `~/prometheus-deploy/scripts` and `src`), a pipx or `uv tool` install, and the install the daemon runs from. Reading and running them still works. Each stored MCP server is checked again before it starts, and one that fails is skipped and named in the log. A checkpoint never copies a link or Prometheus's own files into its store. A restore writes only inside the conversation's own workspace, never through a link, never into Prometheus's own files and never with setuid, setgid or sticky bits.
  - **Behaviour change:** your cron jobs, worker and coding-run launches and command hooks run `bash --noprofile --norc -c`, and `BASH_ENV` and `ENV` are dropped, even from a hook's `env_allowlist`. A job or hook that relied on its login profile for PATH or a variable must set that up itself, for example with `source ~/.profile` at the start of the command. A stored MCP server saved before a check was added may need saving again.
  - **Known limit:** files your own programs read later (your shell's login files, an editor's or another tool's config and plugins) are yours, not Prometheus's, and the floor does not cover them.
  - **Linux:** install the new AppArmor profile and reload it (`sudo cp deploy/apparmor/prometheus-bash /etc/apparmor.d/prometheus-bash` then `sudo apparmor_parser -r -W /etc/apparmor.d/prometheus-bash`). Until you do, the shell keeps its old floor and the daemon reports the profile as stale at startup, with that command. An install outside the profile's default places is named at startup. macOS needs nothing.
- **An agent profile limits what a conversation can run ([GHSA-qgfv-m38j-2c6w](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-qgfv-m38j-2c6w), #860).** Before, a model that named a tool its profile left out (`research` has no file writes; `exclude_tools: [bash]` drops bash) ran it, under the same approvals and floors as the `full` profile. Now such a call is refused with an error naming the profile. A subagent gets only the tools both its type and the conversation's profile allow, `task_create` runs a shell command (`local_bash`, `poll`) only when the profile includes `bash`, and a profile that leaves any tool out starts no worker process (`task_create` `local_agent`, `sessions_spawn`); its subagents keep the limits instead. Deferred tools the profile allows, and tools left out only by `max_tool_schemas`, still run.
- **Dependencies in the lock, for published advisories:** authlib 1.9.1 and dnspython 2.9.0 (#867; CVE-2026-96760, CVE-2026-114614 to CVE-2026-114618, CVE-2026-114620, CVE-2026-114605), joserfc 1.7.7 (#875; CVE-2026-119284), pyasn1 0.6.5 (CVE-2026-119194 to CVE-2026-119197) and graphql-core 3.3.1 (CVE-2026-119286) (#883). All reach Prometheus only through the `evals` extra, and pyasn1 also through the `google` provider.

### Identity and pairing (#864, #865, #866)

- **Identity check:** `POST /api/identity/challenge` lets a paired app check it reached the Prometheus it paired with before it sends its token. The daemon signs the app's 32-byte nonce with its node key, binding the instance id, the node key, and on the TLS port the certificate's SPKI digest. No token, no cookie, nothing written; hello's rate limit. FOUNDATION is now Version 4: the node key may sign identity challenges, and is still never proof of the user (the bearer token is).
- **Pairing:** every route a device joins through (an approved request, an owner code, same-Mac pairing) now hands it `instance_id` and `node_pub`, the key it pins for the identity check. A request that sends `match_code_version: 2` gets a 4-digit code that also covers the node key, so the owner's check confirms it; requests that don't send it get the same code as before. Contract `pairing/0.2`.
- **Status:** `GET /api/status` gains `name` and `fp`, the same values `GET /api/hello` answers, beside `node_pub` and `instance_id`, so a client paired with several Prometheus instances can tell them apart. Additive only; `/health` still carries no identity.

### Voice on another machine (#862, #876)

- Speech-to-text and text-to-speech can use a voice server on another machine. Set `stt.url` (an OpenAI-compatible `/v1/audio/transcriptions` server) or `tts.url` (`/v1/audio/speech`); naming just the server (`http://127.0.0.1:8001`) is enough, and `whisper.url` is accepted for `stt.url`. The key comes from the variable named in `api_key_env`, else `PROMETHEUS_STT_API_KEY` / `PROMETHEUS_TTS_API_KEY`, read from the environment or the env file and never from `prometheus.yaml`. With `tts.voice` empty, now the default, the server picks its own voice.
- If the server can't be reached, that request runs on the local engines and leaves one log line. A refused key or a 400 (an unknown voice or model) also falls back to local, but logs an ERROR. `oara doctor` shows whether each configured server answers. With no url set, voice runs locally as before. This covers Telegram and Discord voice notes, Telegram voice replies, `oara --voice` and the `tts` tool.

### Models and setup

- **llama.cpp with an API key (#877):** a llama.cpp server started with `--api-key` can be used as the main model, in a router rule or fallback, and as a named backend. Name the variable that holds the key in `api_key_env` (the key itself goes in the env file); it is sent as a bearer token on every request, including the probes, and never logged. A named variable that is not set is an error naming it. With no key set nothing changes. An `api_key_env` on an Ollama entry is still refused, since Ollama takes no key.
- **Setup says what it found (#868):** when Prometheus looks for an AI app on this computer (`GET /api/setup/detect`) or on one you name (`POST /api/setup/probe`), it says which app answered (Ollama, LM Studio, llama.cpp, vLLM or another OpenAI-compatible app), which models it serves, and why none is usable when none is: too short a context window, nothing loaded, no chat model, needs a key, or no answer. Configure checks the chosen model the same way. A model needs a window of at least 24,576 tokens. `GET /api/setup/status` lists `local_probe` in `features`.
- **Doctor (#861):** the Config check looks for `prometheus.yaml` where the daemon does (`--config`, then the checkout's `config/prometheus.yaml`, then `$PROMETHEUS_CONFIG_DIR`, default `~/.prometheus`) and names the file it found. Before, a daemon running on `~/.prometheus/prometheus.yaml` logged "config/prometheus.yaml not found" at every start.
- **Config (#873):** five keys nothing read are gone from the shipped `prometheus.yaml`: `model.fallback_provider` and `model.fallback_url` (a fallback model is set under `model.fallback`), and `infrastructure.gpu_host`, `mini_host` and `mini_port`. `oara setup` no longer writes `model.fallback_url`, and the env file `oara init` writes no longer suggests `PROMETHEUS_TELEGRAM_CHAT_IDS`; the chats Telegram answers in are `gateway.allowed_chat_ids`. An existing config with these keys keeps working.

### What the model is sent and what is kept

- **No account name or machine layout in every prompt (#853, #856):** hosted models are sent paths under your home folder as `~/…` instead of absolute paths, and tool descriptions no longer name a person (the brain-vault tool says "the owner's second brain"). They no longer receive this machine's hardware, services and network (the anatomy section, which could include tailnet peer names) in every prompt; they get a pointer to the `anatomy` tool and call it when a task needs the layout. `anatomy.include_in_hosted_prompt: true` restores the old behaviour. Local models are unchanged.
- **A purged chat's facts go too (#854):** purging a chat now also retracts what was learned from it. A fact learned only from that chat is deleted; a fact another chat also supports stays without it as a source; the wiki is rebuilt, insight pages that used a removed fact are deleted, and filed answers that mention one are listed for review and never touched. The preview gives each removal's reason. A failed retraction purges nothing.
- **Daily briefing (#859):** with `gateway.briefing_chat_id` unset, the briefing goes to your private chat (`gateway.owner_user_ids`, else the private chats in `gateway.allowed_chat_ids`), then to `TELEGRAM_CHAT_ID`, and otherwise nowhere, with an error. Before, it went to the first allowed chat, which could be a group. A `briefing_chat_id` you set is used as before.

### Computer use (#847–#852)

- No thumbnail is taken of a window that may show a GTK4 password field: GTK4 reports a password entry as an unnamed text field, which the password check missed, so a picture of a GTK4 sign-in window was sent to Beacon. Any unnamed text field now skips the picture.
- A text field is no longer described by the text it holds. GTK4 names a text view by its contents, so a document's text reached the desktop prompt, the action log and every Beacon. Such fields are now named by their kind alone.
- An app whose process name Linux cuts at 15 characters (GNOME Terminal is "gnome-terminal-") can be used after you pick it.
- A GTK4 menu button ("Main menu", "Open", "View") can be clicked by name: only the toggle that acts is offered, not the wrapper around it.
- When an app pick ends without being turned off (the daemon restarted, or the pick expired after 8 hours), the action log says so, and a reconnecting Beacon no longer shows the app as picked.

### Also

- API clients: `GET /api/pieces` (operator only) lists the pieces Prometheus connects out to, such as a voice box or a model server, as the pieces contract describes: name, whether it is verified, its key fingerprint, address, what it offers and what it is used for, and its health. Nothing adds a piece yet, so the list is empty. Approved pieces will be kept in a new `pieces` table in `devices.db`, created the first time one is saved. (#871)
- Install: a Mac on Python 3.14 installs `oara-prometheus` without a compiler. watchdog has no macOS wheel for 3.14, so pip and uv built it from source there and needed Apple's command line tools. It is now skipped on exactly that platform, and a `file_watch` task checks its folder twice a second instead of being notified. Linux, and Macs on Python 3.11 to 3.13, keep watchdog as before. CI now checks that a Mac installs from wheels alone (#872).
- Docs: a contract for pieces (`docs/contracts/pieces.md`, `pieces/0.1`), the services Prometheus connects out to, such as a voice box or a model server on another computer: found on the local network or at an address you type, approved once, its key pinned and checked, with fallback when it stops answering. Nothing is built from it yet.
- Tests: the worker end-listener test no longer fails now and then under full-suite load (#783, #863).

## 0.9.17 (2026-10-25)

0.9.17 fixes two security issues: chat gateways let anyone in an allowed group approve tool calls and change what the agent remembers, and a shell command the model ran could rewrite the files Prometheus trusts as its own. It pins the Mac app's bundled Python at 3.12.15 (OpenSSL 3.5.9), and updates opentelemetry, filelock and setuptools for published advisories. It also:
- warns when the web API token sits where the agent's shell can read it;
- asks before a file tool writes a project instruction file, and refuses invisible text in skills and memory;
- keeps the memory extractor from skipping messages when its model call fails;
- makes computer use work with SENTINEL off, and type into GTK4 text fields;
- keeps genuine user requests in self-improvement evidence (#788, by @sepehrtaji-dev).

### Security

- **Only a chat gateway's owner approves and teaches ([GHSA-c3c2-8vrj-x346](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-c3c2-8vrj-x346)).**
  - **Before:** the Telegram, Slack and Discord gateways went by which chat a message came from, not who sent it. In an allowed group chat, Slack channel or Discord server, any member could approve or deny the agent's tool calls (including `/approve always` and `/gate off`), have their message run as if the owner had typed it, and add to memory, skills and self-improvement data. Approval prompts and the daemon's own notices that had no chat of their own went to the first allowed chat, so a group listed first saw them.
  - **Now:** each gateway has an owner. Only the owner approves tool calls or uses the owner-only commands. Members can still chat: their messages are recorded as theirs, any tool their message asks for waits for the owner, and nothing they say goes into memory, skills, self-improvement or training data. Approval prompts, cron-failure notices and background-task notices go only to the owner's private chat.
  - **Not affected:** Telegram with only your own private chat allowed, and Beacon and the REST and WebSocket API, which authenticate devices rather than chats.
- **A model's shell can't rewrite Prometheus's trusted state ([GHSA-wq93-7fvg-53pj](https://github.com/OAraLabs/Prometheus/security/advisories/GHSA-wq93-7fvg-53pj)).**
  - **Before:** none of the shell's floors (the macOS sandbox profile, the Linux AppArmor profile, the permission gate's always-denied list) covered the device registry, the config file, the identity files, `MEMORY.md` and `USER.md`, skills, or the scheduled-jobs files. A shell command the model was talked into running could create a trusted device token, rewrite the config, plant lasting instructions, or plant a cron job that runs as the owner. Mainly macOS, where the shell has no write floor.
  - **Now:** these files are under the same floors as your keys. Writing, appending, replacing, deleting, linking, planting a side file and renaming their folders are refused; reading still works, and so do Prometheus's own writers. The file tools refuse the device registry, the config file and the scheduled-jobs files, and ask before writing the identity files, memory or skills. The daemon tests the floor at startup and reports a stale AppArmor profile at ERROR.
- **The Mac app's build pins CPython 3.12.15 and OpenSSL 3.5.9 (#843).** The 0.9.16 app was rebuilt with them by hand; from 0.9.17 every build gets them. They fix CVE-2026-19445 and CVE-2026-19553 (ssl), CVE-2026-82049, CVE-2026-19672 and CVE-2026-87910 (tarfile), CVE-2026-15310 (zipfile), CVE-2026-15806 (urllib) and CVE-2026-17084 (StringPrep). The unused libpython dylib is no longer shipped.
- **opentelemetry 1.45.1 and arize-phoenix-otel 0.17.2 (#844)** fix CVE-2026-114603, in the `evals` extra only. **filelock 4.2.4 and setuptools 84.2.1 (#857)** fix CVE-2026-112940, CVE-2026-112913 and CVE-2026-112907 (filelock) and GHSA-xmj3-9gf7-h52w (setuptools). Only `uv.lock` changes.

### The API token's location is checked

- **What changed.** At startup, in `GET /api/status` and in `oara doctor`, Prometheus says so loudly when the web API token sits where the agent's shell can read it even with the bash read floor on:
  - `web.api_token` is set in `prometheus.yaml`;
  - `PROMETHEUS_API_TOKEN_FILE` names a file outside `~/.config/<name>/*env`;
  - the env file holding the token was moved out of that pattern by `PROMETHEUS_ENV_FILE` or `XDG_CONFIG_HOME`.
- **What to do.** Move the token to `~/.config/prometheus/env` as `PROMETHEUS_API_TOKEN=<token>` (`oara token show` prints it), then remove the setting that held it, and restart.
- Without an active read floor (it is off, or the daemon runs in a container) every location is readable alike, so nothing is said. The warning never names the token or the token file's path.

### Hardening shipped with GHSA-wq93-7fvg-53pj

- **Project instruction files ask first.** A file tool's write to a project instruction file asks the owner, even inside the workspace, with approvals off or under a saved grant. These are the files the prompt assembler loads from the session's workspace upward (`PROMETHEUS.md`, `AGENTS.md` and the other convention files the README lists) and `.prometheus/rules/*.md`.
- **Skills and memory refuse invisible text.** Characters that hide text from a person reading it are refused: tag characters, bidi embeddings, overrides and isolates, the zero-width space, the word joiner, invisible operators, a byte-order mark mid-text, and the supplementary variation selectors. The zero-width joiner and non-joiner, LRM and RLM, the emoji variation selector and a leading byte-order mark stay allowed.

### Memory extraction (#841, #842)

- **A failed model call no longer loses messages (#842, from #832 by @sepehrtaji-dev).** An outage, rate limit or timeout used to look the same as "nothing to remember", so the extractor's cursor moved past the batch. Now the cursor stays where it was and the next pass retries the batch.
- **JSON-shaped output with no facts is logged (#841, from #807 by @lijinhongucl-pixel).** A reply that looks like JSON but yields no facts logs a WARNING. Prose with no brace, `[]` and `{"facts": []}` stay quiet.

### Self-improvement keeps genuine user requests (#788, by @sepehrtaji-dev)

- GEPA's request evidence no longer drops a message whose `provenance` is `user` just because its trust flag is false. Untrusted messages from other sources are still withheld.

### Computer use (#845, #846)

- **The desktop cockpit works with SENTINEL off (#845),** the shipped default. Before, Beacon never saw its own app pick, any step, the end of a task or a thumbnail, because only SENTINEL built the signal bus the cockpit rides.
- **A GTK4 app's text fields can be set (#846).** GTK4 reports them as "text box", a role the candidate table did not offer, so a task could never type into GNOME Text Editor or any other GTK4 field.

### Upgrading from 0.9.16

- **Linux with the AppArmor profile:** reload it BEFORE restarting the daemon. Until you do, the daemon reports a STALE PROFILE at ERROR:
  ```
  sudo apparmor_parser -r -W /etc/apparmor.d/prometheus-bash
  ```
- **Telegram:** if you allow only your own private chat, nothing changes. If you allow a group, set `gateway.owner_user_ids` to your Telegram user id.
- **Slack:** set `gateway.slack.owner_user_ids`. Until you do, nobody on Slack can approve, and Slack messages don't add to memory.
- **Discord:** the owner of the bot's Discord application is the owner unless you set `gateway.discord.owner_user_ids`.
- **Telegram notices:** approval prompts with no chat of their own, cron-failure notices and task notices go to `gateway.briefing_chat_id` when it is a private chat, else to your private chat, else nowhere. A group `briefing_chat_id` is not used for them, with a warning.
- **File-tool writes to identity files, memory, skills and project instruction files now ask you,** even with approvals off or under a saved grant.
- **API clients:** `GET /api/status` gains a top-level `warnings` list of `{code, level, message, fix}`.

## 0.9.16 (2026-10-21)

0.9.16 makes a fresh setup listen on this machine only until you choose otherwise, and turns on the context compactor that installs made by `oara setup`, setup mode and Beacon's first run never had. It updates certifi and Pillow for published advisories. It also:
- makes Beacon's model list show whether your own AI is reachable, and name it;
- makes `oara doctor` and the boot check look for your model server where the config says it is;
- removes the `CancelledError` traceback that every shutdown and restart logged;
- makes `oara pair --owner` fit a Beacon on this Mac as well as one on another computer.

### Security

- **Setup mode listens on this machine only unless you choose otherwise (#833).**
  - **Before:** a daemon started with no config and no `--bind` (pip, brew, source, `oara install-service`) listened on every interface until setup finished. Anyone on the same network could try the six-digit pairing code. A right guess (5 tries in a million per start, within the code's 15 minutes) returned the daemon's API token, and five wrong guesses locked the owner out until a restart.
  - **Not affected:** the Mac app (always loopback), the container image (it sets `PROMETHEUS_WEB_BIND` on purpose), and anyone who ran `oara setup` first.
  - **Now:** to set up a headless box from another computer, start it with `oara daemon --bind 0.0.0.0`. Setup mode then listens on every interface, and so does the daemon it becomes.
- **certifi 2026.10.19 and Pillow 13.0.0 (#839).** They fix PYSEC-2026-4320 (certifi) and CVE-2026-112395, -112397, -112400, -112404, -112895, -112896, -112897 and -112899 (Pillow). Only `uv.lock` changes; the floors in `pyproject.toml` are unchanged.

### The context compactor is on for installs Prometheus set up (#834)

- **What went wrong.** No config written by `oara setup` (interactive or `--fast`), by setup mode, or by Beacon's first run turned the compactor on. Without `compaction.enabled` it is not built, so those installs have run without it since it shipped in June. The template ships it on. LCM still summarised history between turns, but nothing kept a long multi-round tool turn inside a small local window.
- **What changed.**
  - Every writer now writes `compaction: {enabled: true}`.
  - At start, a config with no `compaction.enabled` follows the template, turns the compactor on, and logs a warning naming the line to write. The file is not edited.
  - An explicit `compaction.enabled: false` stays off.

### Beacon's model list tells the truth about your own AI (#835)

- The Local row's `available` follows the last probe of the primary. It was always `true`.
- `GET /api/models` re-probes the primary when that probe is older than `backend_probe.ttl_s`.
- The row is labelled with the engine and the model it serves, for example "llama.cpp · Qwen3.8-27B", instead of "Local".
- A primary the registry does not probe (LM Studio, vLLM, a cloud primary) stays available, as before.

### Doctor probes the configured address (#836)

- **What went wrong.** The boot check and the chat `/doctor` used `model.base_url` only for llama.cpp. For every other provider they probed `model.fallback_url`, by default `localhost:11434`. So an Ollama, LM Studio or vLLM server at any other address, and any cloud model, was reported "not responding". `oara doctor` defaulted every local provider to `:8080`, and asked `/v1/v1/models` for a base ending in `/v1`.
- **What changed.**
  - Every check probes the address the provider is reached at: `model.base_url`, else its base-URL variable, else its default.
  - Ollama is asked `/api/tags`. The OpenAI-shaped servers are asked `/v1/models`, once.
  - A cloud primary gets an info row instead of a probe.

### Clean shutdown (#837)

- **What went wrong.** Stopping or restarting the daemon logged a `CancelledError` traceback at ERROR. The daemon cancelled the web server's task, so uvicorn never ran its own shutdown, and its shutdown steps (withdrawing the network announcement, stopping the pairing sweeper) ran only as the process exited.
- **What changed.** The web server now shuts down properly when it is stopped. It waits at most 5 seconds for open requests.

### `oara pair --owner` fits this Mac and another computer (#838)

- The code banner and the expiry line no longer say "the other computer".
- When the code is used, the terminal says whether that Beacon was on this Mac or on another computer, from what the daemon saw. A relay on this machine, such as Tailscale serve or cloudflared, counts as another computer.
- The `owner_code` frame's `redeemed_by` gains `this_host`.
- The example device name in the owner-code tests and docs is "Alex's MacBook Pro".

### Upgrading from 0.9.15

- **Setup from another computer:** start the daemon with `oara daemon --bind 0.0.0.0` (or set `PROMETHEUS_WEB_BIND`). Without either, setup mode now listens on this machine only.
- **Compactor:** an install whose config has no `compaction.enabled` gets the compactor at its next start, with a warning naming the line to write. To keep it off, write `compaction.enabled: false`.
- **Beacon and other API clients:** the Local row of `GET /api/models` is labelled with the engine and the model it serves, and carries `detail` (the served path) when the primary was probed. Its `available` can now be `false`.
- **No migration.**

### Known issues

- The known issues listed for 0.9.13 still apply.

## 0.9.15 (2026-10-19)

0.9.15 raises the aiohttp floor to 3.14.4, which fixes three advisories against 3.14.3 and earlier, and makes the `slack` extra install aiohttp, which the Slack gateway needs. Example device names in the docs and tests are now generic.

### aiohttp 3.14.4 (#829)

- **What changed.** uv.lock moves aiohttp from 3.14.3 to 3.14.4, and yarl from 1.24.2 to 1.25.1 (aiohttp 3.14.4 requires it). 3.14.4 fixes CVE-2026-111063, CVE-2026-111064 and GHSA-2g87-pp6c-29x5.
- **The floor.** The `discord` and `full` extras now require `aiohttp>=3.14.4`, so `pip install -U` cannot keep an installed 3.14.3.
- **Where it applies.** Prometheus uses aiohttp only as a client: discord.py for the Discord gateway, and slack-bolt for the Slack gateway. It runs no aiohttp server. The 0.9.14 Mac app and Docker image shipped 3.14.3; the 0.9.15 builds ship 3.14.4.

### The `slack` extra installs aiohttp (#830)

- **What went wrong.** The Slack gateway uses slack-bolt's `AsyncApp` with Socket Mode, which imports aiohttp. Neither slack-bolt nor slack-sdk declares aiohttp, and the `slack` extra didn't either, so `pip install 'oara-prometheus[slack]'` without `discord` or `full` installed none. The gateway then failed to start with "slack-bolt is required", although slack-bolt was installed. The Mac app and Docker image install the `discord` extra too, so they were not affected.
- **What changed.**
  - The `slack` extra requires `aiohttp>=3.14.4`, the same floor as `discord` and `full`.
  - When a module the Slack gateway needs is missing, the error names that module and points at `pip install 'oara-prometheus[slack]'`.

### Generic example device name (#829)

- Pairing docs, comments, tests and fixtures use "Alex's MacBook" as the example device name. The pairing seal test vector was re-sealed with its own key and nonce, so only its plaintext and ciphertext changed.

### Upgrading from 0.9.14

- **No config change and no migration.**
- A pip install with the `slack` extra gains aiohttp on upgrade.

### Known issues

- The known issues listed for 0.9.13 still apply.

## 0.9.14 (2026-10-17)

0.9.14 fixes two faults that appear when Prometheus is installed as a package rather than run from a Prometheus checkout, for example with Homebrew. The daemon no longer runs `git fetch` in whatever repository happens to surround its install, and its status no longer reports that repository's commit as its own. A Prometheus checkout, such as a deploy clone, behaves exactly as before.

### The origin refresh runs only in a Prometheus checkout (#826)

- **What went wrong.** Every 5 minutes the daemon refreshed `origin/main` by running `git fetch` three directories above its own code, in whatever repository git found there.
  - On a Homebrew install that is Homebrew's own repository (`/opt/homebrew`), so a brew-installed daemon fetched Homebrew's repository and wrote `refs/remotes/origin/main` into it every 5 minutes.
  - A package installed into a virtual environment inside one of your own projects did the same to that project.
  - No credentials were involved.
- **What changed.** The refresh runs only from a Prometheus checkout, which must pass three checks:
  - the code sits at `<root>/src/prometheus`;
  - `<root>/pyproject.toml` names `oara-prometheus`;
  - git's top level is `<root>` itself.

  Anywhere else (Homebrew, pip, `uv tool`, the Mac app), the refresh is skipped without a log line, and `/api/status` reports `origin_fetch.state: "not_checkout"`.

### Status reports commits only from a Prometheus checkout (#827)

- **What went wrong.** The same lookup fed `/api/status`: `running_sha`, `tree_head`, `stale` and the deployment block all described the surrounding repository. On a Homebrew install:
  - they showed Homebrew's commit, and Beacon on iOS displayed it as the RUNNING version;
  - after `brew update`, the heartbeat sent "new code on disk this process isn't executing. Restart to go live." when nothing about Prometheus had changed.
- **What changed.**
  - Outside a Prometheus checkout, `running_sha` and `tree_head` are `null`, `stale` is `false`, and the deployment state reads `not_checkout`, so the false restart nudge is gone.
  - If git can't be run to decide, the fields read `unknown`, as before.
  - In a checkout nothing changes.

### Upgrading from 0.9.13

- **On an install that isn't a Prometheus checkout** (Homebrew, pip, `uv tool`, the Mac app), `/api/status` changes:
  - `running_sha` and `tree_head` are `null`, where they read Homebrew's commit or `"unknown"`;
  - `deployment.state`, and `/health`'s `deployment_state`, read `not_checkout`;
  - `checkout` gains `source_checkout`: `false`, or `null` when git could not be asked.

  Beacon on iOS hides its RUNNING row instead of showing another repository's commit. A client that ignores unknown fields and accepts `null` there is unaffected.
- **No config change and no migration.** A Prometheus checkout, such as a deploy clone, is unaffected.

### Known issues

- The known issues listed for 0.9.13 still apply.

## 0.9.13 (2026-10-16)

0.9.13 fixes tool calling on local models. A local turn can now call every tool, where since late July it could reach only the dozen or so tools always sent to it. It also does the following:
- shrinks the first request of a local turn from about 19.2k to about 13.8k tokens on the reference install;
- puts the llama.cpp reply cap back to 4096, so a 32k session no longer compacts early;
- makes Beacon show the text of turns the loop ends itself;
- sends Ollama the context window Prometheus plans for;
- reports context-window guesses and dead overrides at startup;
- makes `oara doctor` say what a local turn is actually offered.

Read "Upgrading from 0.9.12": the daemon no longer puts project files from its own directory into the prompt, `always_loaded` now applies only to the old catalog, and `context.reserved_output` is no longer read.

### Every tool can be called on a local turn (#819)

- **What went wrong.** Since #121 (31 July), a local turn sent the model only the `always_loaded` tools, about a dozen. The others were meant to be found with `tool_search`, but that never worked on llama.cpp:
  - A model does not call a tool that isn't in the request's tool list.
  - llama.cpp's grammar for Qwen's tool format only allows listed tool names and their declared arguments. `tool_search` returned a tool's schema as text, which doesn't add the tool to that list.

  On 0.9.12 the 27B on the reference install called none of 7 plain requests that needed such a tool (scheduling a job, searching past conversations, the wiki, an MCP tool, a subagent, and so on).
- **What changed.** A local turn now offers every tool:
  - Ten common tools carry their full schema: `bash`, `read_file`, `write_file`, `edit_file`, `grep`, `glob`, `web_search`, `web_fetch`, `agent` and `ask_user`.
  - Every other tool is a short stub: its name, a one-line description, and its argument names with their types. An enum's values are listed when there are 8 or fewer.
  - The list is sorted and built once per turn, so it is the same in every round and the server's prompt cache keeps working.
  - A call to a stubbed tool is checked against the tool's full schema. A wrong call is refused with the full schema and a minimal valid example, at most twice per tool per turn.
- **Measured** on the 27B with 12 plain requests, each needing one of the stubbed tools and none naming it:
  - The right tool was called in 12 of 12, and called first in 12 of 12.
  - The first call's arguments were right in 11 of 12. The twelfth, a `memory` update, left out an argument and got it right two calls later, after one refusal.
  - Before choosing stubs we compared them with a single `call_tool` dispatcher. Both found the right tool equally often, but the dispatcher got the arguments right on the first try in 9 of 12, against 11 of 12 for stubs.
- **Fallback rounds.** When a round is served by another model (the provider fallback after an authentication or billing failure, or the circuit breaker's model fallback), its tools now follow the model that serves it: stubs for a local model, every full schema for a cloud one.
- **Cloud turns are unchanged.** They still get every tool with its full schema.
- **To keep the 0.9.12 catalog,** set `tools.deferred_loading.local_catalog: names`.

### Smaller first request on local turns (#820)

- **Round 0** is a turn's first request, before any conversation. With every tool offered, it was 19,198 tokens on the reference install, 59% of a 32k window. It is now 13,809.
- **What was cut:**
  - On llama.cpp at tier light, the Qwen formatter no longer adds a prose tool list and a JSON example to the system prompt. The tools are already in the request, and the example contradicted Qwen's own format. About 1.4k tokens.
  - The daemon no longer puts the project files from the directory it was started in into the prompt (about 2.8k tokens on the reference install, where that directory is the deploy checkout and the file is Prometheus's own developer guide). A session bound to a workspace with `/workspace` still gets that workspace's files.
  - Saved files appear as a count and a location instead of a full listing. The model lists them with `glob` when it needs a name. About 1.1k tokens.
  - Stub descriptions are capped at 80 characters.
- **The project-file and saved-file changes apply to cloud turns too.** The stub cap affects only local turns, the only place stubs are used.
- **A new check:** the regression gate now fails if Prometheus's own part of round 0 goes over 7,400 tokens. The operator's files (memory, USER.md, SOUL.md and so on) are not counted.

### The llama.cpp reply cap is back to 4096, so a 32k session compacts on time (#813)

- 0.9.12 asked llama.cpp for up to 8,192 reply tokens, a quarter of a 32k window. Compaction keeps room for the next reply, so on the reference install the compaction line fell from 26,214 to about 22.3k tokens, and a first turn was summarised after two or three tool results.
- The cap is 4096 again, as it was before 0.9.12. A per-model `max_output_tokens` still overrides it, and a reply cut at the cap is still told to send its work in smaller pieces.

### Beacon shows the text of turns the loop ends itself (#811)

- **What went wrong.** Some turns end with text the loop writes rather than the model streams. That happens for the repeat guard, the iteration cap, two empty replies, the context pre-flight, an overflow, the circuit breaker, a boundary escape and the divergence halt. The WebSocket bridge forwarded only streamed text, so Beacon showed an empty reply while the text sat in history.
- **What changed.** The bridge now sends any part of the final text that didn't stream, and `chat_done` carries the loop's `stop_reason` when the loop ended the turn. The field is absent when the model chose to stop.

### Ollama gets the context window Prometheus plans for (#815)

- **What went wrong.** Prometheus spoke to Ollama through its OpenAI-compatible `/v1` route, which can't set the context window. Prometheus planned for the model's trained length (262,144 tokens for qwen3.5:9b) while Ollama served its default window. A prompt longer than the served window was cut from the front with no error. Measured: 36.8k tokens sent, 32,768 kept, the start of the system prompt gone.
- **What changed.**
  - Prometheus now uses Ollama's native `/api/chat` and sends `num_ctx`: the window it planned for, never above the model's trained length.
  - It also sends `num_predict`, the reply cap.
  - A request without a planned window uses the window the model is already loaded at, so it doesn't force a reload.
  - Thinking is still off by default, now as `think: false`.
  - The backend probe reports the window a loaded model serves.

### Context-window problems are reported at startup (#814)

- **Warnings at boot** for:
  - a window that is a guess: the local server reported none, or a backend has neither a measured window nor a `context_limit`;
  - each `context.model_overrides` entry that no served or routed model matches;
  - a backend planned above its trained length;
  - `context.reserved_output`, which is no longer read.

  `/api/status` reports them too, in its context block (`fallback`, `unmatched_overrides`).
- **One way to match overrides.** The window, the reply cap and the compaction threshold all match a model's override the same way: by exact id, then by GGUF file name (`/models/a/X.gguf`, `X.gguf` and `X` are the same model). A moved GGUF keeps its override; a renamed one does not. If two keys name the same file, neither applies, and a warning says so.
- **Known cloud windows.** grok-4.5 is planned at 500,000 tokens and kimi-k2.6 at 262,144, from the vendors' figures. Before, both got the 1,000,000 default. Any other cloud model on the default gets one warning.
- **One reply room.** `/context`, document sizing and the token budget now reserve the request's actual reply cap, the same number compaction uses, instead of `reserved_output` (2,000).

### `oara doctor` says what a local turn is offered (#819)

- Under the new catalog, the "Advertised tools" row counts every tool a local turn gets, for example "51 of 51 registered offered to a local model (10 with their full schema, 41 as stubs)". Before, it counted the `always_loaded` list, and it warned about a list that no longer decides anything.
- The chat `/doctor`, the boot line and `/api/tools/deferred` report the same.

### `tool_search` finds what the model means (#816)

- `select` accepts near misses such as "cron create" or "the lcm_grep tool", and resolves one only when exactly one tool fits.
- A miss lists the 5 closest names instead of every tool and skill, which was about 1,700 tokens.
- Each tool declares one or two plain requests it answers ("schedule a recurring job") that the search ranks on. These never reach the schema.
- This matters less now that every tool is offered, but it still applies under `local_catalog: names` and for skills.

### Telemetry records the tools a round actually sent (#818)

- The lucky-guess marker ("a tool was called without being offered") recomputed what had been offered, and got it wrong after routing or a fallback. 25 of the 28 lucky guesses recorded on the reference install were mislabels.
- Each round now records the tool names it sent, and a round that sent a different set writes its own `tool_sets` row. Expect far fewer lucky guesses on dashboards.

### Under the hood (#810, #812)

- **A regression gate** for local tool calling and context: hermetic tests run in CI, plus a real-model suite for a local GPU in `scripts/local_gate/`. The audit behind this release is in `docs/audits/local-tools-audit-2026-10-16/`.
- **The parity harness** matches the session-title and summary side calls by kind, in any order. The turn's own requests still have to match exactly.
- Hardening: daemon process is non-dumpable on Linux; the service unit no longer passes keys through the environment

### Upgrading from 0.9.12

- **Local turns offer every tool.** No config change is needed.
  - `tools.deferred_loading.always_loaded` is ignored under the default `local_catalog: stubs`. If you added a tool to it to make it reachable (`agent`, say), that is no longer needed.
  - `local_catalog: names` brings back the 0.9.12 catalog.
- **A hand-set 4096 reply cap for a local model** (`context.model_overrides.<model>.max_output_tokens: 4096`) is now the default for llama.cpp, so the override can go.
- **The daemon no longer reads project files (PROMETHEUS.md, CLAUDE.md, AGENTS.md and the like) from the directory it was started in.** If you started the daemon inside a project to give it that project's instructions, bind a session to the project with `/workspace` instead. The CLI is unchanged.
- **`context.reserved_output` is no longer read.** It logs a warning at startup and can be removed. The reply room is each model's reply cap.
- **New startup warnings** for unmatched overrides and guessed windows change nothing at runtime, but they point at config worth checking.
- **Ollama is reached at `/api/chat`, not `/v1`.** A proxy in front of Ollama has to pass `/api/chat`. Prometheus now asks for a window explicitly: if that differs from the window a model is loaded at, Ollama loads the model again at the requested size, and a larger window uses more memory.
- **New wire fields:**
  - `chat_done.stop_reason`;
  - `/api/tools/deferred`: `full_schema_count`, `stub_count`, `local_catalog`, `always_loaded_applies`;
  - `/api/status`'s context block: `fallback` and `unmatched_overrides`;
  - the `tool_advertisement` telemetry row: `catalog` and `stubs`.

  A client that ignores unknown fields is unaffected.

### Known issues

- **Local models still make some argument mistakes on stubbed tools.** In the release run, one first call in 12 left out a required argument. The refusal with the full schema led to a correct call, but it cost two extra calls.
- **Round 0 is still about 13.8k tokens of a 32k window on the reference install,** about 5.8k of it the operator's own files. Long local sessions still compact. Beacon can't show the breakdown yet: no per-component overhead reaches the client.
- **The known issues listed for 0.9.12 still apply.** These include a call the cap cuts off still being able to end the turn through the circuit breaker, the gaps in cut-off checking, #798, #799 and #800.

## 0.9.12 (2026-10-15)

0.9.12 makes compaction count in the server's own tokens and retry once when a server says the prompt is too long, lets Beacon sessions use subagents, gives each model its own reply-size cap and refuses a tool call that the cap cut off, and fixes two smaller faults: `web_search` failing with a blank error, and Beacon badging every reply "untrusted". It also carries the one change from 0.9.11, which was tagged but never published. Read "Upgrading from 0.9.10": local sessions will compact more often, and the reply cap is no longer a flat 4096.

### Compaction counts in the server's tokens, and retries once (#805)

- **What went wrong.** On 2026-10-15 a Beacon session on a local model with a 32,768-token window reached 28,915 prompt tokens by llama.cpp's own count (88%) without compacting. The window was right and so was the threshold (26,214, which is 80%). The trigger compared them with a characters-divided-by-four estimate that reads low: a median of 1.067 against the server's count over 279 compactions on the reference install, and 1.19 to 1.32 on that session's web-search results. Past 32,768 llama.cpp refuses the request; since #716 that ends the turn with "too long… /reset", and the turn's work is lost. There have been 133 such refusals since August.
- **Calibration.** After each round the loop tells the compactor what the provider counted for the prompt it sent (`usage.input_tokens`). The compactor keeps that ratio over its own estimate, per session; a session's first round borrows the model's last ratio. The ratio is clamped to 1.0 to 1.5: never below 1.0, because Ollama's `prompt_eval_count` leaves a cached prefix out and a low count must not make compaction fire later than before; never above 1.5, so one odd count, such as an image, can't shrink the window to nothing. It is used by the threshold, the projected-overflow rule, the pre-flight check, the fallback window check, and the summarizer's own chunk size. At a ratio of 1.0 every number is what it was, and a degraded round (another model served it) is skipped.
- **Retry once on a "too long" refusal.** A `context_overflow` (llama.cpp, OpenAI-compatible and Anthropic shapes) carries the prompt's real size and the real window. The real size becomes a calibration observation, and the stated window is learned, which only ever lowers a window and lasts for the process. That covers a cloud model with an unlisted window, which was budgeted at 1,000,000 tokens and never compacted before the provider refused. The round then runs again with compaction seeing the prompt over the line, once per round. A second refusal, a degraded round, or no compactor ends the turn with the same explanation as before; if the pre-flight, now holding the server's numbers, sees that the compacted prompt still can't fit, it ends the turn without a second request. The retry is recorded as a `context_overflow_retry` row in `subsystem_runs`.
- **Events.** `context_compaction` and `context_compaction_noop` now give token counts in the server's tokens, plus `calibration` and `tokens_before_estimated`.
- **Not changed.** `/context` and Beacon's meter still show the bare estimate. A steer drained into the refused request isn't re-sent with the retry (the same as the degenerate-output retry). A learned window isn't saved; a restart forgets it until the next refusal.

### Subagents work from Beacon (#806)

- **The `agent` tool from Beacon, REST and WebSocket turns.** `run_daemon()` builds two loops. #761 and #762 attached the subagent spawner to the one that Telegram and the CLI use, but the web context that every Beacon turn runs on had no tool metadata at all, so from Beacon `agent` always answered "SubagentSpawner not configured". The printing-press registry was missing there the same way. The web context now gets the other loop's own metadata, not a copy.
- **A boot check.** `loop_tool_metadata_divergence` logs an error if the two loops ever carry different keys.
- **Unchanged.** A subagent runs on the daemon's primary model, as it already does from Telegram; a session's `/qwen` route does not carry over.

### Each model gets its own reply cap; a cut-off tool call is refused and explained (#806)

- **The cap.** `max_tokens` was hard-coded to 4096 for every request. It is now 4096 only for models Prometheus knows nothing about. The order is: `context.model_overrides.<model>.max_output_tokens`; the route's own `max_tokens` (which was ignored until now); a table of known cloud models (qwen3.8-max 16384, and 32768 for models that think inside the cap); 8192 for llama.cpp; then 4096. The result is clamped to the vendor's documented maximum. On a window a local server measured, one reply never asks for more than a quarter of it (32768 gives 8192, 16384 gives 4096). The compactor's projected-overflow rule plans around the cap actually sent. It is wired into both daemon loops, the CLI and coding runs.
- **A cut-off tool call is never run.** On 2026-10-15 a Beacon session on qwen3.8-max wrote a report into `write_file` and `bash` over five rounds, and each call arrived as `{}`, until the circuit breaker ended the turn. Providers now name every call whose arguments don't read as a JSON object, and the loop never runs one. If the reply ended at the limit, the model is told the call was cut off at N tokens, that nothing ran, and to send it in smaller pieces. "Ended at the limit" means the stop reason says so, or the output tokens reached the cap; the second signal matters because DashScope reported `finish_reason: tool_calls` on all five cut replies. A call with unreadable arguments in a reply that ended normally is refused as "not valid JSON, not run". These refusals stay out of the repeat guard, so a second cut call isn't blocked as a repeat of the first `{}`.
- **Replaces #685.** That pull request is superseded; its tests are carried over.

### `web_search` names the error and retries once (#806)

- The tool printed only the exception's text, and several httpx errors have an empty one, so every failure read "web_search failed: " with nothing after it. The failures took 60 to 125 ms, against 600 to 900 ms for a good search, and on a scratch daemon the next try a second later worked.
- It now reads `web_search failed: ReadError (tried 2 times)`, after one retry with a 1 s pause.

### Beacon no longer badges every reply "untrusted" (#806)

- `ConversationMessage.is_trusted` defaults to false and nothing set it on the model's own replies, so every assistant row since 2026-06-10 is stored as untrusted and Beacon badged every reply that way. `GET /api/sessions/{id}/messages` now reports an assistant reply of user provenance as trusted and every other row as stored. There is no migration, and the model never saw the difference: its untrusted banner applies only to user-role turns of non-user provenance.

### Coding mode sees files at the repo root (#802, fixes #801; first tagged as 0.9.11)

- **`code_glob` and `code_grep` now match `**/` against zero directories, too.** They read `**/` as "at least one directory", so `**/*.py` never listed `export.py` at the root, `code_grep`'s default `**/*` never searched a root-level file, and `src/**/*.py` missed the files directly under `src/`. In the runs reported in #801, a model that could see only the test file rewrote it and broke it.
- Only matches are added: everything else about the patterns is unchanged (`*` still spans `/`, and `?` and `[...]` work as before). The tools' descriptions are unchanged.

### Upgrading from 0.9.10

- **Local sessions will compact more often.** On a 32k window about 19k tokens are the system prompt and tool schemas before any conversation, so the 80% line leaves about 7k tokens of real conversation. That is what 80% means once it is measured in the server's units. If it proves too eager, `compaction.threshold_pct`, or a per-model `compaction_threshold_pct`, is the knob. No config change is needed.
- **The reply cap changed for every request.** A llama.cpp model now asks for up to 8192 tokens (and no more than a quarter of a measured window), a known cloud model gets its table value, and an unknown model keeps 4096. A route that sets its own `max_tokens` now has it honoured. Set `context.model_overrides.<model>.max_output_tokens` to pin one model's cap; `config/prometheus.yaml.default` has a commented example.
- **Two fields changed on the wire.** `context_compaction` and `context_compaction_noop` carry server-token counts plus `calibration` and `tokens_before_estimated`, and `GET /api/sessions/{id}/messages` reports an assistant reply as `is_trusted: true`. A client that ignores fields it doesn't know is unaffected.
- **A coding run's `code_glob` and `code_grep` can return more files than before,** never fewer.

### Known issues

- **A call the cap cuts off can still end the turn.** The circuit breaker counts repeated cut-off refusals like repeated malformed calls: three in a row trip it, and on a local model its remedy is to raise the adapter tier, which doesn't help with length. A model that keeps sending an oversized call may end the turn instead of sending smaller pieces. Not changed here, because loosening the breaker is a gate decision.
- **Cut-off checking has gaps.** It doesn't cover a call that a local adapter extracts from text, a subagent still runs with a flat 4096-token cap, and MiMo documents `max_completion_tokens`, not the `max_tokens` we send, so our cap may not apply there (#688).
- **A daemon started with `--config <path>` outside the search path does not hand that path on (#799, #800).** A managed coding run is accepted and then refuses with "coding mode is disabled" (#799). The `prometheus.jobs.daily_briefing` cron job reads its config through the search path instead (#800; found by reading the source, not yet seen in a run). An install whose config is at `config/prometheus.yaml` in the checkout or at `~/.prometheus/prometheus.yaml` is unaffected.
- **The memory extractor can save no facts, silently, when the model pretty-prints its JSON (#798).** Each extraction call is recorded as a success and nothing is parsed, so no new facts are saved and the wiki doesn't grow. Seen with a 7B model on Ollama. The log line `MemoryExtractor: persisted 0 memories from N messages` is the only sign.
- The known issues listed for 0.9.10 still apply.

## 0.9.11

0.9.11 was tagged (`v0.9.11`) but never published: there is no release, wheel or app for it. Its one change, the `**/` fix for `code_glob` and `code_grep` (#802), is in 0.9.12.

## 0.9.10 (2026-10-14)

0.9.10 keeps the work of a turn that hits its round cap, stops a model that breaks down at a very large context from poisoning the conversation, makes compaction cover every message and start earlier on large windows, and closes two gaps around subagents. Read "Upgrading from 0.9.9": the compaction threshold moved, `context.compression_trigger` is retired, and built-in subagents now have tools.

### Turns that run long (#775, #782)

- **A turn that hits its round cap keeps its work (#775).** On 2026-10-13 a Beacon turn ran 200 model rounds and 223 tool calls, hit the cap, and the whole turn was rolled back; on Telegram, Slack and Discord the user's own message went with it. The cap is a budget stop, not a failure, so every round that completed is now kept, the same way a user stop keeps it.
  - The loop raises `MaxTurnsExhausted` (still a `RuntimeError` with the old message, so gym, ladder and coding mode are unchanged), answers any tool call left without a result, and ends the turn on a plain note naming the limit.
  - Web and Beacon save the turn, stream the note, and add `stop_reason: "max_turns_exhausted"` and `max_turns` to `chat_done`. Telegram, Slack, Discord and REST `/api/chat` save it and reply with the note. The CLI keeps it. A worker reports `max_turns_exhausted` as its reason instead of a generic error. A real failure still rolls back.
  - **`model.max_turns` is a config key** (default 200). It counts model rounds, separately from `max_tool_iterations_cloud`, which counts tool calls; that is why a configured 500 never bound the turn above.
- **`/api/status` reports the live round cap (#782):** `iteration_ceilings.max_turns`, read from the live loop, and `null` when the bridge isn't wired.

### A model that breaks down no longer poisons the conversation (#777, #786)

- **A garbage round is dropped, retried once, and otherwise ends the turn.** On 2026-10-13 `qwen3.8-max` broke down twice at about 241k tokens of context, once with digits and C0 control bytes in the visible text and once with 6,416 tokens of `"0 00 000"` in its thinking. Both rounds were saved as ordinary history, and a background task's completion then woke the session and read them back.
  - The check runs right after the model returns, before any tool is dispatched or the round is saved, on the visible text and the thinking separately: any C0 control byte except tab, newline and carriage return, or a run of at least 200 non-space characters that is under 5% letters and at least 85% one character.
  - The first bad round is dropped (never appended, saved or dispatched) and the model is called once more with a nudge. A second in a row ends the turn on a note naming the context size, model and provider, with stop reason `degenerate_output`. A clean round resets it.
  - Streamed garbage is cut from what the turn keeps: the web bridge sends a `chat_discard` frame.
  - A background task whose session's last round was dropped and ended no longer re-engages it; its result is still notified.
- **Every firing is evidence.** Each firing and recovery writes a `subsystem_runs` row (input and cached tokens, window, compaction threshold and its source, requested and served model, provider, which test fired and where) plus a WARNING, and `/health` shows a summary by model and provider. That is the data per-model compaction thresholds get set from.
- **The incident round is pinned verbatim (#786):** the test now uses the exact 448 characters and 28 C0 bytes the daemon persisted.

### Compaction (#778, #784, #787)

- **The threshold is 80% of the serving model's window (#778).** It was 75% of the window less the output reserve, and on a 1,000,000-token cloud window that meant compacting at 746,928 tokens, long after the model above broke down. Set a model's own line with `context.model_overrides.<model>.compaction_threshold_pct` or `compaction_threshold_tokens` (the smaller wins if both are set; none ship). `/context`, the startup line and every `context_compaction` event name which rule decided.
  - A pass also runs when the next round would not fit: the current size, plus the request's `max_tokens`, plus the largest tool result of the last five rounds, compared with the window. The event says `trigger=threshold` or `trigger=projected`.
- **Compaction no longer leaves messages out.** The summarizer used to get one prompt capped at 18,000 characters, and every message past that was dropped: in live telemetry 309 of 3,334 compactions did this, and the worst replaced 1,685 messages with a summary of 46. The span is now packed into chunks that fit the summarizer's own window, each chunk is summarized, and the parts are merged. A single message bigger than a chunk is cut to fit and counted.
  - **Cost:** on a small local summarizer, a very large span becomes many calls. A span of about 900k tokens is roughly 34 calls before that turn's model call, on the order of ten minutes or more. At ordinary local sizes a span still fits one call, as before.
- **Passes now get under the line.** A pass aims at 70% of the line, not just under it. The protected tail never starts on a tool result (that left a result whose call had been summarised away, which every provider rejects). If the tail doesn't fit, the largest older tool results in it are trimmed first (marked, and the last complete tool round is kept), then turns are yielded. The question the current turn is answering is never lost: it rides along verbatim. A session that still can't get under is marked stuck once and not re-summarised while the turn is unchanged.
- **`context.compression_trigger` is retired.** Only a class nothing used ever read it. A config that still sets it gets one startup warning naming `compaction.threshold_pct`, and `migrate` maps Hermes' `compression.threshold` to it.
- **Beacon can see compaction happen (#784).** A new session-scoped `context_compaction` frame reports `start` (with `chunks_total`), `progress` (`chunks_done`, `chunks_total`, `progress`), `done` (`tokens_before`, `tokens_after`, `duration_ms`, `converged`), `failed` (with a reason that names an exception type only) and `noop`, each with the threshold, its source and the trigger, and `agent_progress.phase` is `compacting` while a pass runs. A pass that pays for no summary reports nothing. The frame is documented in `docs/guide/api.md`; the existing `context_compaction*` telemetry events are unchanged. This is the daemon half of beacon-desktop#283.
- **A Stop during compaction stops the turn (#787).** A cancellation was caught by the call wrapper and read as "the summarizer returned nothing", so the turn went on to the model. It now propagates under every `on_failure` mode, still after the run row is written. The same fix means a cancelled memory-extraction batch is re-read next pass instead of skipped, and a Stop during a teacher escalation stands instead of being recorded as a failed teacher call.

### Relative paths in a workspace session (#770, #771, #785)

- **A relative output path resolves to the session's workspace and no longer prompts.** In a session bound to a workspace, a relative path on `write_file`, `edit_file` and `notebook_edit` (#770) and now `download_file`, `tts` and `image_generate` (#785) is ruled on, and written, at `<workspace>/<path>`. Before, each prompted ("relative path … target is unknown"), and the model then made the same write through bash where nothing asked.
  - `../` that escapes the workspace still prompts, on the workspace boundary. With no session workspace a relative path still prompts, as before. Strict and cautious modes still prompt on every write. The resolved path still goes through the always-denied floor and `denied_paths`.
  - `download_file`, `tts` and `image_generate` now resolve a relative path against the session's working directory (#771). They used the daemon's own, so an approved `destination="x.bin"` landed beside the daemon.
  - `image_generate` may write under the session workspace's `images/` folder, but only when that folder resolves inside the workspace.
  - The file-mutation verifier looks for a relative write in the workspace, not in the daemon's directory, so it no longer reports "claimed but file absent" for a file that is there (#770).

### Subagents (#793, #794, #795)

- **The router-escalation subagent runs its tool under the turn's gate (#789, security).** With `router.escalation.enabled`, a tool call that failed validation too often was handed to a subagent on a stronger model whose loop had no permission checker, so its `bash` call ran with no approval for the commands the gate holds, no denied paths and no audit row. It now runs under the same gate. Escalation is off by default.
- **Built-in subagents have their tools (#790).** Every built-in agent definition named its tools `Bash`, `FileRead` and so on, which this daemon doesn't have, so each ran with none. They now name the real tools: `general-purpose` and `worker` get `bash`, `read_file`, `write_file`, `edit_file`, `glob` and `grep`; `explorer` and `planner` get `read_file`, `glob` and `grep`; `verification` gets `bash` and the read tools. A name that does not resolve is logged.
  - **A subagent only gets tools something named.** An agent type with no definition is refused with the known types in the error (it used to get every tool the parent has), and a definition that lists no tools gets none (it used to get all of them too). An explicit tool list still works for any type.
- **Ending a turn withdraws what its subagent was waiting on (#791).** When the parent turn was cancelled while a subagent waited for approval, the request left the queue but no client was told, so a card and a Telegram prompt stayed up. It is now withdrawn the way a worker's request is: `approval_resolved` with `resolution: "withdrawn"`, a notice to the chat that was asked, and a resolution row. A late answer is still 410. An end-to-end test now covers the whole path: it reaches an owner device, blocks until answered, a denial refuses the call, an unanswered request is denied at expiry, and each answer is audited against whoever gave it.

### Rejected WebSocket logins say who (#779)

- **A rejected WebSocket auth now logs which client and why.** Each rejection has its own reason (`malformed auth frame`, `not an auth frame`, `missing token`, `unknown token`, `revoked device`, `auth frame timeout`), and the line names the peer, the revoked device's id and name when the token belonged to one, and the handshake's `Origin` and `User-Agent`, truncated. Repeats from the same peer and reason within five minutes are counted ("and N more"). The client is still told only `unauthorized`.
- **A token leak found while testing is closed.** At DEBUG level the `websockets` library logs every frame it receives verbatim, including `{"type": "auth", "token": …}`. It is off by default, but anyone who turned DEBUG on to chase a connection problem would have written the token to their log. Auth frames are now redacted from that log.

### Upgrading from 0.9.9

- **The compaction threshold moved to 80% of the window,** with the projected-overflow rule. On a small window that is a few thousand tokens later than before. Pin a model's own line under `context.model_overrides` if you want it earlier.
- **A config that sets `context.compression_trigger` logs one warning at startup** ("config key context.compression_trigger is retired and does nothing; use compaction.threshold_pct instead"). The key never did anything; remove it.
- **`chat_done` may carry `stop_reason` and `max_turns`; there are two new session frames,** `context_compaction` and `chat_discard`, and `/api/status` gains `iteration_ceilings.max_turns`. A client that ignores frames it doesn't know is unaffected.
- **In a workspace session, a relative output path for `download_file`, `tts` and `image_generate` is allowed without a prompt** and written in the workspace.
- **A model's `agent` call now does something.** An unlisted `subagent_type` is an error naming the known types, and the built-in types now have real tools: `general-purpose` and `worker` can run `bash` and write files, under the gate and as the `system` origin, so a command the gate holds for approval is held.

### Known issues

- **Beacon does not yet use the new frames.** Until it follows (beacon-desktop#283), Beacon shows no compaction progress, and shows a dropped round's text followed by the retry or the error note, because it doesn't handle `chat_discard`.
- **An approval raised inside a subagent has only been checked as far as the queue, the gate, the REST route and the notifier.** Delivery to a real Beacon and a real Telegram client is unchecked. The request is filed under the subagent's own id (`subagent:<parent conversation>:<id>`), not the parent conversation, so a scoped device that owns the parent conversation does not see it, and the shared API token can answer it as it can any request that isn't a worker's.
- **`read_only` on an agent definition is a label nothing enforces:** `verification` is marked read-only but has `bash`.

## 0.9.9 (2026-10-13)

0.9.9 closes a way for a model-written shell on a Mac to reach the same-Mac pairing secret, and a way around the read floor on both Mac and Linux, makes the `agent` tool work, reads PDFs in the Mac app without PyMuPDF (AGPL), drops the unused Anthropic SDK, and adds a startup banner. Read "Upgrading from 0.9.8": Linux hosts with the AppArmor floor must reload its profile, `--version` prints different text, and an earlier default `denied_paths` list now resolves to the new one.

### Security (#764)

- **A model-written shell on a Mac can no longer read, write or move the same-Mac pairing secret.** `pair.secret`, in `~/Library/Application Support/Prometheus/pairing/`, is what `POST /api/pair/local` (and `POST /api/setup/pair` in setup mode) trades for an owner device token, and the request has to come from loopback, which every shell on the same Mac meets. Measured on macOS 15 before the change: `cat` printed the secret, `read_file` on it was allowed without a prompt, `write_file` could plant a secret of the agent's choosing, and `grep --root ~/Library` returned its contents.
  - The Seatbelt floor denies reading and writing the pairing folder, and the folder named by `PROMETHEUS_LOCAL_PAIRING_DIR` when it is set. `bash_allow_ssh` does not change this.
  - The gate's always-denied list, the shipped `denied_paths` and the config template now include the pairing folders for the Mac and Linux locations, and the folder this process would actually mint into. Differently-cased spellings are refused on macOS.
  - `grep` and `glob` now prune with that built-in floor as well as your `denied_paths`. Before, `denied_paths: []`, or a config holding an earlier list, let `grep --root ~` print a file the gate itself floors.
- **Renaming a parent folder no longer escapes the Seatbelt floor.** `mv ~/.config ~/cfg && cat ~/cfg/prometheus/env` printed the env file (the master key), because `~/.config` itself matched no rule; moving `Application Support/Prometheus` did the same to the pairing secret. The floor now refuses to rename, replace or re-mode each folder above a protected one (`~/.config`, `~/Library`, `~/Library/Application Support` and its `Prometheus` folder), up to but not including the home folder. Creating, writing and deleting files inside them still works. Hard links, symlinks and moving a prepared folder into place are refused too.
- **The boot probe now proves both refusals by outcome:** the pairing secret can't be read, and `~/.config` can't be renamed.
- **On Linux, renaming `~/.config` no longer escapes the AppArmor floor (#766, #776).** The same move worked there: `mv ~/.config ~/cfg && cat ~/cfg/prometheus/env` printed the file (measured on Linux 7.0 with the shipped profile loaded, against a dummy env file). The profile now refuses writes to `~/.config` itself, which a rename or replace needs. Creating, writing and deleting files inside it, and `touch ~/.config`, still work. The boot probe checks the rule by outcome, by renaming `~/.config` onto itself, which is refused under the rule and moves nothing without it. If the loaded profile is older, shells stay confined by it and the daemon logs an ERROR with the reload command, and `oara doctor` shows the same.

### The agent tool works (#762)

- **The `agent` tool no longer always fails.** It answered "SubagentSpawner not configured" on every call, because the daemon never gave it a spawner. It now runs a subagent on the same model as the turn that called it and returns the subagent's answer; the calling turn waits for it.
- **A subagent runs under the same gate as the turn that spawned it.** Its tool calls are checked like any other, approvals apply and a denial stops the call. A subagent can't spawn another.

### The `anthropic` extra installs nothing (#769)

- **`[anthropic]` no longer installs the Anthropic SDK, which nothing in Prometheus imports:** the Anthropic provider speaks HTTP itself. The SDK and three packages only it brought (jiter, docstring-parser, sniffio) leave Prometheus.app, the Docker image and `[full]`. The fourth, `distro`, becomes a declared dependency on Linux: the system prompt's OS line uses it, and it had only ever been installed by accident, through the SDK. The extra's name stays, empty, so `pip install 'oara-prometheus[anthropic]'` and `uv sync --extra anthropic` still work. Nothing changes for using Claude models.

### PDFs and large images without PyMuPDF (#767)

- **PDF text comes from pypdfium2 and image downscaling from Pillow; PyMuPDF (AGPL-3.0) is no longer a dependency.** The Mac app, which shipped without PyMuPDF, now reads PDFs and shrinks large images like every other install. The comparison on ten real PDFs (two-column papers, a 59-page IRS publication with tables, forms, scans, Chinese and Japanese) is in `docs/audits/pdf-extraction/`: the same text in the same order once ligatures and line-break hyphens are normalised, and 1.3 to 2 times faster.
- **A filled PDF form keeps what was typed.** Each page's filled form fields follow its text as a `[Form fields]` block of `name: value` lines (8 of 8 values in the test form; PyMuPDF's text carried 6). Empty fields and unchecked boxes are left out.
- **A large image is shrunk to exactly 2,576 px on its long edge,** not by halving, which could leave it up to twice that. Images up to twice the cap are still sent as captured.
- Scanned PDFs without a text layer still give no text: neither library does OCR.

### A default style for pages, reports and PDFs (#765)

- **`beacon-plate` is now a builtin skill.** When the agent builds an HTML page, report, dashboard or PDF, it loads this house style unless you ask for another one or have your own brand. It was in the copy-in `skills/` library before.
- It adds one line to every system prompt (its name and one sentence, about 35 words). The full guide, about 2,000 tokens, arrives only when the agent loads it.
- It covers print and PDF: page backgrounds that reach the sheet edge, page numbers, break rules, and the headless Chrome command.
- Its Google Fonts link is a request to Google; the guide says so and gives the offline fallback.

### Startup banner (#759)

- **`oara daemon`, `oara setup` and the interactive chat open with a banner on a terminal.** It shows the wordmark, the port the daemon listens on and the model it serves, each only once it is known; never an address, a token or a path. Nothing is printed when stdout isn't a terminal, for `oara --once`, with `--quiet` (`-q`) or `OARA_NO_BANNER=1`, and `NO_COLOR` makes it plain text.
- **`oara --version` prints `◉ prometheus <version> · OAra Labs`.** It used to print `Prometheus <version>`. On a terminal that can't show `◉` it prints `prometheus <version> - OAra Labs`.

### Fixes

- **A photo described for a model that can't see is described once, not twice (#755).** The description was added to the message twice, glued together.

### Upgrading from 0.9.8

- **`oara --version` has new text** (see above). A script that matches the old `Prometheus <version>` should match the first `x.y.z` in the line instead.
- **A default `denied_paths` list from an earlier release now resolves to the new one (#764).** Setup copies the template, so each install holds the list of its day. A config that holds a previously shipped list exactly, in order, gets the new list, and the daemon logs one INFO line at boot saying so; a config already holding the new list is silent. Any other list, `[]` included, is yours: it is used as written and keeps the override warning. One effect: the oldest shipped list has a relative entry the gate refuses at boot, so a config still carrying it now boots with the new list instead of refusing.
- **Every system prompt has one more line, for `beacon-plate` (#765).** If you copied `beacon-plate.md` into `~/.prometheus/skills/` earlier, your copy is the one used.
- **A model's `agent` call now succeeds,** so a turn that used to get an error from it now waits for the subagent.
- **Linux hosts using the AppArmor floor must reload the profile after upgrading:** `sudo apparmor_parser -r -W /etc/apparmor.d/prometheus-bash`, after copying the new `deploy/apparmor/prometheus-bash` to `/etc/apparmor.d/`. It is a root-loaded file, so upgrading Prometheus doesn't change it. Until it's reloaded, `~/.config` can still be renamed, and the daemon says so at boot. The new profile works with the old daemon, so reload it before restarting the daemon.

### Known issues

- **Built-in subagent types get no tools.** Their definitions name tools (`Bash`, `FileRead`, ...) this daemon doesn't have, so `general-purpose`, `explorer`, `planner`, `worker` and `verification` subagents answer from the model alone.
- **How an approval request raised inside a subagent appears in Beacon and Telegram has not been checked.** A subagent has no session of its own.

## 0.9.8

A Beacon on another computer can now become the owner's own device, so it can approve workers. Workers also behave better at the edges: their approval requests end when they do, and their time limit is a setting that counts only working time. Read "Upgrading from 0.9.7": a worker's time limit no longer comes from the model, and a late answer to an approval is now a 410.

### Owner devices on other computers (#748, #750)

- **`oara pair --owner` makes a Beacon on another computer an owner device (#748).**
  - Run it on the machine Prometheus runs on. It asks the daemon for a one-time code (8 digits, 5 minutes, one use), prints it, and waits to report who used it and from which address. Ctrl-C cancels it.
  - Only the API token, from that machine, can mint a code (`POST /api/pair/owner-codes`; `GET`/`DELETE /api/pair/owner-codes/{id}` report on it and cancel it). An owner device can't mint one.
  - The other computer's Beacon sends the code to `POST /api/pair/owner` (`{code, device_name, platform}`, no token needed) and gets an owner device token of its own, listed with `owner_source: "owner-code"`. Unlike the API token, that device can approve a worker's request (#744). The token is in the answer in clear, so redeem over TLS, a tailnet or loopback.
  - Re-pairing this Mac never revokes it, and neither does another computer's redemption. Every failure is one `401 invalid_code`.
  - Each code issued or redeemed is announced to the owner's open Beacons (an `owner_code` frame).
- **Wrong guesses can't switch an owner code off (#750).**
  - Five wrong tries shut out one address (an IPv6 /64 counts as one). At most ten wrong tries a minute are checked from everyone together; past that, tries are refused unchecked until the minute passes, the right code included.
  - No number of guesses ends a code, so a stranger can delay a redemption but never cancel it. A code gets about 50 chances in 10^8.
  - The terminal warns as wrong tries come in, and the code's status carries `wrong_attempts`.
  - `oara pair --owner` shows a code only on a terminal (over ssh, `ssh -t`), so asking the agent to run it, or piping it, can't put the code in a transcript or a log.

### Workers (#751, #752)

- **A worker's approval requests end when the worker does (#751).** Before, a worker stopped at its time limit left its request pending for as long as the approval window lasted.
  - When a worker's process ends for any reason (it finished, ran out of time, was stopped or killed, or a context-overflow retry replaced it), its requests leave the queue at once.
  - Every client gets `approval_resolved` with `resolution: "withdrawn"` and a `reason`, so the card drops everywhere. The chat that was asked gets a notice that it was withdrawn and nothing ran. Anything still waiting on it gets a denial.
  - A daemon shutting down or restarting withdraws everything still pending, the same way.
  - Approving or denying a request that has ended is **410** `no_longer_active`, with how it ended: withdrawn and why, already approved, already denied, expired, or no record (the daemon restarted). The body keeps `ok: false` and the usual keys. A scoped device still gets 404 for a request that isn't its own conversation's.
- **A worker's time limit is `workers.timeout_minutes`, default 60 (#752).**
  - The limit counts working time only: time spent waiting for a person to approve something doesn't count.
  - The agent can't set it. `task_create`'s `timeout_seconds` is for shell, watch and poll tasks, and is ignored for a worker; `tasks.default_timeout_seconds` no longer applies to workers either.
  - A worker stopped for time tells its conversation so: "stopped after N minutes — time limit", with its limit, any approval wait that didn't count, and what to try next.

### Models

- **Gemini and xAI keys can be checked (#740)** by `POST /api/setup/check-key` and `POST /api/model/check-key`, which answered `unsupported_provider` for them before. Both services answer an invalid key with HTTP 400 rather than 401, so the check reads each service's own error code for a bad key. Gemini's key is checked against its native model list.

### Upgrading from 0.9.7

- **Workers now stop after 60 minutes of working time** unless you set `workers.timeout_minutes`. A limit the agent passed to `task_create`, or `tasks.default_timeout_seconds`, no longer applies to workers.
- **A late approve or deny is now 410 `no_longer_active`.** It used to be `200` with `ok: false`. A client that reads only the status code should treat 410 as "this request is gone".
- **One more route answers without a token:** `POST /api/pair/owner`. It needs a code minted on the daemon's own machine, and wrong guesses are rate-limited per address and in total.
- The `owner_code` frame's `locked` event and the code status `locked` no longer occur: wrong guesses don't end a code.

### Known issues

- If `web.bind` is set to a specific LAN address (not `0.0.0.0` or loopback), worker approval requests are refused (fail closed); use `0.0.0.0` or home-network mode.

## 0.9.7

Prometheus can now be reached from more than one device. Phones and other computers pair with the owner's approval and get their own scoped tokens, and the home network gets TLS. This is also the first release with a Mac app and an official Docker image. Read "Upgrading from 0.9.6" before you restart the daemon: existing device tokens become scoped, and on macOS the shells a model writes lose `~/.ssh`.

### Security

- **Every shell a model writes runs behind the bash tool's floors (#659).**
  - This covers `task_create` shells and poll checks, model-created cron jobs and coding-run commands. They ran unconfined before, and three of them received the daemon's full environment, keys included. They now get the scrubbed environment and the read and write floors.
  - `security.bash_confinement` now defaults to `auto` (the 0.9.6 template shipped `off`). If a floor marked required isn't available, the command is blocked instead of run.
- **On macOS, model-written shells can't read your secrets (#712).** With `bash_confinement: auto`, every shell a model writes runs under a Seatbelt profile. It denies reading and writing `~/.ssh`, `~/.gnupg` and `~/.config/*/*env`, which holds the API token, provider keys and bot tokens. `security.bash_allow_ssh: true` re-opens `~/.ssh` only.
- **The listen address is yours to choose (#693).**
  - `--bind` > `PROMETHEUS_WEB_BIND` > `web.bind` > `0.0.0.0`. An invalid value refuses to start rather than guess.
  - A loopback bind refuses requests addressed to a foreign host name, which blocks DNS rebinding.
  - New configs are written with `web.bind: 127.0.0.1`. Existing configs are not changed.
- **An empty `PROMETHEUS_API_TOKEN=` no longer serves the API open (#717).** Before, that happened even when the env file held a token.
- **Setup refuses a key or token with a line break or another control character (#738).** The env file is line-based, so such a value could add a second variable, such as an API token. Keys and tokens are also capped in length, and a value that isn't text is refused.
- **A worker never gets the API token, and only a person approves its request (#744).**
  - Every child the daemon starts (a worker, a spawned agent, a coding run) gets the bash tool's scrubbed environment, with only the provider keys put back. The API token, `PROMETHEUS_API_TOKEN_FILE` and the gateway tokens are never passed on.
  - Approving a worker's request takes a device token: the owner's device, or the scoped device whose conversation it is. The API token and an open daemon get `401 not_a_person`, and the request stays pending.
- **A desktop thumbnail goes only to a device that owns the task's session (#742).** A scoped device used to receive every session's thumbnails, or any session it named. The owner's device still sees every session, and a task started on Telegram shows only there.
- **Agent tasks and coding runs start Python with `-P -s` (#709).** A file in the working directory can no longer shadow a real module.
- **Logs give the length of what a person sent, never the text (#641).** API keys and bot tokens show only their last 4 characters (#645).
- **Every approval answer records who gave it (#661):** token, device, or chat user. It goes in the audit log and the `approval_resolved` event.
- **Dependency updates in the lock: multidict 6.9.1 (CVE-2026-104874, #682) and strawberry-graphql 0.332.0 (CVE-2026-107727, CVE-2026-107728, #702).** These fix `uv` installs and the deploy only. `pip install -U` doesn't move either package: pyproject sets no multidict floor, and under pip the evals extra still resolves strawberry-graphql 0.316.0.

### More than one device: pairing, per-device tokens, home network

- **Request to join (#697, #698, #699).**
  - A new phone or computer calls `GET /api/hello` (name, version, fingerprint), then `POST /api/pair/requests`.
  - The owner approves in Beacon, in Telegram (opt-in: `pairing.telegram_prompts`), or with `oara pair list|approve|deny`.
  - The approved device receives its own token, encrypted to a key it sent.
  - Requests are on by default and rate-limited; `pairing.requests_enabled: false` turns them off.
- **Per-device tokens (#692, #696, #698).**
  - A device token sees and manages only the sessions it creates, and can revoke only itself. Every other route is operator-only.
  - Revoking a device closes its open connections.
  - Owner devices count as the operator, except that they can't enrol devices or define MCP servers.
- **Home network (#700, #721).**
  - `network.home_network: true` with a bind that reaches the LAN serves TLS on ports 8006 and 8011 (`web.tls_api_port`, `web.tls_ws_port`). The certificate is over the instance key: P-256, TLS 1.2 or later, AEAD ciphers only. Plain HTTP then listens on 127.0.0.1 only.
  - Clients pin the certificate. Its SHA-256 starts with the fingerprint `GET /api/hello` advertises.
  - Home network needs TLS. Plain HTTP on the LAN happens only with the explicit `network.allow_plaintext_lan: true`.
  - With the optional `[discovery]` extra (zeroconf), the daemon announces itself as `_prometheus._tcp` on private addresses, in home-network mode only.
- **`oara doctor` reports home-network mode (#700, #727).** When `network.home_network` is on, the Home network row says whether it can work, whether it is safe, and whether the daemon will announce itself. The Web bind row says when TLS serves the LAN and plain HTTP stays on 127.0.0.1. Both rows read the same prediction the daemon's boot makes.
- **A second computer can join over TLS (#745).** An approved join request that came in on the TLS listener is now told to connect back on `https://` and `wss://` (the TLS ports), and is given the certificate pin to check. Before, it got plain `http`/`ws` addresses that only listen on 127.0.0.1 in home-network mode, so the second computer paired and could never connect.
- **Switch from a client (#700, #724).** `GET`/`PUT /api/network` saves `this_mac` or `home_network` to the config file. `POST /api/restart` (operator only) applies it: the daemon re-execs in place, in the same process, re-reads the env file, and comes back with the same fingerprint. A request from a web page (one with an `Origin` header) is refused.

### Prometheus.app for Mac (#695, #711, #722, #728, #694, #696, #708)

- **A signed, notarized app in a zip, for Apple silicon on macOS 13 or later**, with its own Python 3.12. It installs the daemon as a login item. `oara install-service` on macOS now writes a LaunchAgent too (#691).
- **It listens on this Mac only** until the config says otherwise. A LAN bind on the app falls back to loopback unless home network (TLS) or `allow_plaintext_lan` is on.
- **New app installs start in the `cautious` permission mode:** every shell command the model runs, and every file write, asks first. `/gate cautious` selects it anywhere.
- **Beacon on the same Mac pairs with a one-time file secret** (`Prometheus --pair`, then `POST /api/pair/local`). It gets an owner device token, never the master key.
- The app ships without PyMuPDF (AGPL), so PDF text extraction and image downscaling are unavailable in it. It ships the `[discovery]` extra, and each copyleft package's license text is in `Contents/Resources/licenses/`.

### Docker image (#714)

- **`ghcr.io/oaralabs/prometheus`**, for linux/amd64 and linux/arm64, tagged `0.9.7`, `0.9` and `latest`.
  - It's published after the PyPI release, with the anthropic, mcp, slack, discord and push extras.
  - It runs as a non-root user and accepts `PROMETHEUS_API_TOKEN_FILE`.
  - A compose example is in `docs/guide/docker.md`.
- It leaves out mDNS discovery, which doesn't cross Docker's default bridge network.
- **Running in an OpenShell sandbox (#734).** `packaging/openshell/` holds a thin image on top of the official one, plus a default-deny policy.
  - The policy allows only the model server on the host, the cloud providers (OpenRouter included, #735), Telegram, Slack and Discord.
  - Only `/sandbox` and `/tmp` are writable.
  - `docs/guide/openshell.md` says what was tested: OpenShell 0.1.3 on Linux amd64. You build that image yourself; the release doesn't publish it.

### Computer use (Linux, X11; off by default)

- **A person can run a desktop task** with `/computer <goal> [app:…] [text:"…"]` on Telegram, or from a Beacon device marked for it (#650–#657, #662, #663).
  - Only a person can start one: a Telegram sender on the allowlist, or a marked device. The API token and models can't.
  - Turning it on takes `computer_use.enabled: true`, a declared local target, and the `[computer]` extra (`cua-driver==0.28.2`).
- **Consent is the app the person picks.** It covers clicks and Tab/Escape in that app. Return, typing, menus, and buttons such as Send, Delete or Pay ask every time, as approve-once.
  - `/gate off` doesn't waive desktop prompts, `/approve all` skips them, and web content is never offered.
  - Each task has ceilings: 20 steps, 600 s and 10 approvals.
- **Stop always works:** `/computer stop`, Beacon's Stop, or the REST or WebSocket stop. An action already in flight may still land.
- Actions are chosen by fixed rules, not a model. A task ends when its one action has run (#672, #674, #664, #665, #710). After each step, a thumbnail of the approved window can go to marked devices that own the task's session (#701, #742); this is experimental and not yet verified with the pinned driver.

### Spawned workers (#713, #715, #719, #720)

- **A worker runs on its conversation's model route,** or on the one worker model the operator chose (`workers.model`, or `GET`/`PUT /api/workers/model`). It never runs on a model the agent names.
- **It takes its brief as one turn and exits with a result.**
  - If it runs out of context on another route, it's retried once on the conversation's route.
  - When `sentinel.enabled` is on, its result comes back into the conversation that spawned it, Beacon included. SENTINEL ships off.
- **A worker can ask for approval.** The request shows up in the parent conversation as approve-once, and only a person can approve it, with a device token (#744).
- **A daemon restart stops the task processes it can no longer supervise (#731).**
  - Each task process records its pid and start time when it launches.
  - On restart, a still-running task process is stopped with its whole process tree.
  - A pid that is gone, or now belongs to another process, is left alone.
  - Before, such a process outlived the daemon untracked.

### Models and the agent loop

- **OpenRouter is a cloud provider (#732).** Setup accepts `{"provider": "openrouter", "api_key": …}`. The default model is `anthropic/claude-sonnet-5`, a paid, tool-capable model.
  - `POST /api/setup/check-key` tests a key before it's saved. It covers OpenRouter, Anthropic and OpenAI, and answers `ok`, `bad_key`, `no_credit` or `unreachable`.
  - OpenRouter's `vendor/model` ids are no longer counted as free local traffic. Unpriced models are reported as unknown, not free.
- **Change the provider, model and API key after setup (#737).** `GET`/`PUT /api/model` and `POST /api/model/check-key`, operator only.
  - A change is saved to the config file and applied on restart (`POST /api/restart`). Cloud providers only.
  - The key is checked first, and a rejected key writes nothing. It goes to the env file only, never the config.
  - Switching providers drops the old vendor's key, base URL and key variable from `model:`. A value pinned by `PROMETHEUS_PROVIDER` or `PROMETHEUS_MODEL` answers `409 model_overridden`.
- **Gemini and xAI can be chosen in setup (#739):** `POST /api/setup/configure`, `oara setup --provider gemini` or `xai`, and `GET /api/setup/detect` offer them, and `PUT /api/model` can switch to them.
  - The env-file template now names `GEMINI_API_KEY`. It said `GOOGLE_API_KEY`, which the daemon never read.
  - Their keys are saved without a check: the key checks cover OpenRouter, Anthropic and OpenAI.
- **Every setup failure answers with a stable code (#738)**, listed in `docs/contracts/setup-errors.md`. Before, some answered in bare text.
  - Setup now refuses a provider it doesn't offer. Before, one was written into the config.
  - An unexpected error is coded JSON that never echoes the exception's message.
- **`PROMETHEUS_OLLAMA_URL` and `PROMETHEUS_LLAMA_CPP_URL` now work (#725).** They set the main model's URL when it uses that provider; otherwise the daemon logs a warning. Before, they did nothing.
- **A prompt too long for the backend's window now ends the turn with a plain explanation and the server's numbers (#716),** not "400 Bad Request". The CLI and every worker now compact like the daemon, using the server's real context window (#718).
- **A `null` for an optional tool parameter takes its default (#666),** rather than failing or becoming a file named "None". This applies to local models; cloud models skip the adapter.
- Microcompaction never makes a tool result longer (#648). A cloud run's breaker recovery no longer starts microcompaction (#637).
- `/mimo` now defaults to mimo-v2.6-pro, ahead of v2.5's retirement on 2026-10-21. The picker labels gpt-6-astra "no tool calls" (#686).
- `POST /api/chat` uses the daemon's full runtime system prompt (#680).
- **MiMo refuses forced tool calls with a clear error (#726).** MiMo supports only `tool_choice: auto` and silently drops anything else, so a forced tool call now fails with an error that says so; automatic tool choice is unchanged. Contributed by Sepehr-Taji (@sepehrtaji-dev).
- Every tool's example call, which a model is shown after a malformed call, now validates against that tool's own input model (#670).

### Memory, telemetry and learning

- **Edits to `MEMORY.md` and `USER.md` reach the next turn without a restart (#679).**
- Memory confidence decays by elapsed time, not once per AutoDream pass (#646). AutoDream and GEPA pause while Prometheus is in use (#644).
- `infrastructure.telemetry_enabled: false` now really turns telemetry off in the daemon (#639).
  - Local telemetry records each turn and response, and how each turn ended (#638, #640, #649). A repaired call that is then refused counts its repairs (#671).
  - It now keeps some content: redacted model prose, and the first 500 characters of each tool result, redacted.
- The golden-trace export runs off the event loop (#706).

### Other

- In cron jobs you create, `python3` is the daemon's own interpreter (#651). Model-created jobs don't get this.
- The daemon reports its real version (#642).
- `scripts/deploy.sh`'s B6 step checks the model choices instead of re-applying them (#643).
- The guides cover this release's features: TLS and the network modes, cautious mode, restart, workers, the Seatbelt floor and Docker (#733).
- The README leads with the always-on daemon (#658, #673). The README, the API and install guides and the config template now describe TLS in home-network mode and `oara install-service` on macOS, which they still denied.
- Project: the PR-gating workflows also run in a merge queue (#730), and the workflow actions are on current releases (#723). A Linux test switches a real daemon to home-network mode, restarts it, and checks that it comes back on TLS (#729). Tests pin that a marked device reaches the computer-use binding of its own sessions only (#743).

### Upgrading from 0.9.6

- **Device tokens you minted before become scoped.** They can chat and manage only the sessions they create, see none of the earlier conversations, and get 403 `operator_only` elsewhere (including `/api/status` and `/api/config`). The global token is unchanged.
- **On macOS (terminal installs too), model-written shells lose `~/.ssh`, `~/.gnupg` and `~/.config/*/*env`.** Agent `git` over SSH and gpg-signed commits fail. Set `security.bash_allow_ssh: true` (SSH only) or `security.bash_confinement: off`.
- **Two new routes answer without a token, wherever the daemon listens:** `GET /api/hello` (name, version, fingerprint) and `POST /api/pair/requests` (rate-limited, and it needs your approval). `pairing.requests_enabled: false` turns join requests off.
- **Behind a reverse proxy or tunnel, name it in `web.trusted_proxies`.** Forwarded headers are otherwise ignored, so every client looks like 127.0.0.1.
- **A config without `web.bind` still listens on every interface.** `oara doctor` and the startup log now warn about it. Set `web.bind: 127.0.0.1` to keep the daemon on this machine.
- **If your config came from the 0.9.6 template, edit `slash_commands.mimo.model`.** It sets `mimo-v2.5-pro`, which overrides the new default and stops working on 2026-10-21.
- **The daemon writes `~/.prometheus/node/instance.key` and `instance.crt` at boot.** Keep them: the key is the fingerprint paired devices pin.
- `oara install-service` with no systemctl or launchctl now exits 1. `/gate on` restores your configured mode, and re-running `oara setup` keeps it.

### Known issues

- If `web.bind` is set to a specific LAN address (not `0.0.0.0` or loopback), worker approval requests are refused (fail closed); use `0.0.0.0` or home-network mode.
