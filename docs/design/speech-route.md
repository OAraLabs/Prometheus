# Speech route: a reply read aloud, phrase by phrase

Design, 2026-11-13. The agreed stack: apps (Beacon for iOS and the desktop) talk only to Prometheus. OAra Voice, the
voice box, does speech-to-text and text-to-speech and nothing else, behind Prometheus. Prometheus hands an app the
reply as spoken audio, one phrase at a time, so the phone starts speaking before the reply has finished. Detecting
when someone starts and stops talking stays on the device that has the microphone.

This note says what the speech route is, who may call it, how phrases are cut, how the voice box is configured and
checked, and what happens when it is down. Section 10 lists the small questions settled here, and why.

## 0. In brief

- Four routes: `GET /api/speech` (what works right now), `POST /api/speech/transcribe` (audio in, text out),
  `GET /api/sessions/{session_id}/speech` (a session's reply as a stream of spoken phrases) and
  `POST /api/speech/speak` (any text as the same stream).
- The owner and chat-only devices may call all four, with chat's limits: a chat-only device hears only its own
  sessions.
- `speech` appears in the `subscribed` ack's `server_capabilities` when a voice box is set up. An app that does not
  see it behaves as today.
- Phrases end at sentence ends, line breaks and tool calls, never inside a code block, and are never longer than 200
  characters. Code blocks are not read; the listener hears "Code block skipped."
- The voice box is the one Prometheus already uses (`stt.url` / `tts.url`, or one the owner approved by its address).
  Nothing new to configure.
- When it is down, the route says so and why, and says where in the text it stopped. The app reads the rest with its
  own voice and tells the person plainly. Prometheus never quietly swaps in a worse voice.

## 1. What exists, and what this adds

Prometheus already reaches a voice box over the OpenAI audio API (`infra/voice_remote.py`): `POST
/v1/audio/transcriptions` and `POST /v1/audio/speech`, a bearer key from the env file, and `GET /health`. A box joins
by `stt.url` / `tts.url` in `prometheus.yaml`, or by its address with one approval (`docs/contracts/pieces.md`). The
WebSocket `chat_upload` already transcribes a voice message into a chat turn (`voice_input`).

What is missing is the other direction: the reply, spoken, under the device's own key. The speech route adds it, plus a
plain transcription route so an app can use the voice box as its speech-to-text source without making a chat turn.

## 2. Routes

All four are under `/api/`, behind the bearer middleware. None is public.

### 2.1 `GET /api/speech`: what works right now

```json
{
  "version": 1,
  "stt": {"configured": true, "state": "ok"},
  "tts": {"configured": true, "state": "down", "reason": "unreachable"},
  "audio": {"mime": "audio/wav"},
  "limits": {"upload_bytes": 2097152, "phrase_chars": 200, "spoken_chars": 5000,
             "speak_chars": 20000, "streams": 4}
}
```

- `state` is `ok`, `down` or `unknown` (configured, not yet checked). `reason` is present when `down`: `unreachable`
  or `refused` (the box refused its key). Only these, which are about the box or its key, change a half for everyone
  (section 6.2).
- One request can also fail as `rejected` (the box refused that request: a phrase it will not take, audio it cannot
  decode, a bad model or voice name) or `failed` (that answer could not be used, such as audio that is not WAV). Those
  appear in that request's answer only.
- Answering it may check the box (section 6.2). It never says the box's address, its key, or the key's variable name.

### 2.2 `POST /api/speech/transcribe`: audio in, text out

- **Body:** the audio bytes as they are. `Content-Type` names the type: one in `gateway.media`'s audio allowlist
  (shipped: ogg, mpeg, wav, mp4 for m4a, webm). A missing `Content-Type`, `application/octet-stream` or any type not
  on the list is 415.
- **Query:** `language` (optional; 2 to 8 characters of letters and `-`, passed to the box as is).
- **Checks:** the same as a voice message on any other surface (`gateway/media_guard.py`): the declared type against
  the allowlist, the size against `gateway.media.max_file_size_mb` and the 2 MB `/api` body cap, whichever is smaller,
  and the bytes' own signature against the declared type when that type has a known signature (every shipped audio
  type does). The body is read as a stream with a running count and refused the moment it passes the cap: the
  middleware's cap reads only `Content-Length`, which a chunked upload does not send.
- **200:** `{"text": "..."}`. An empty transcript is `""`, not an error. Leading whitespace and `/` are removed, repeatedly,
  until neither leads (section 10, D4).
- **Refusals:** 400 `bad_audio` (signature does not match, or empty), 413 `too_large`, 415 `type_not_allowed`, 400
  `bad_language`, 503 `speech_unavailable` (section 7). An upload whose `Content-Length` already says it is over 2 MB
  is refused by the daemon-wide body check first, as `413 {"error": "request body too large"}`: match on the status.
- A transcription holds one of the caller's slots while it runs (section 8).

Prometheus does not send the transcript anywhere. The app sends it as the person's message with `POST /api/chat/send`,
so a spoken turn lands in the chat the person is in, by the same path as a typed one.

### 2.3 `GET /api/sessions/{session_id}/speech`: a reply, spoken

The response is a stream (section 2.5). A reply is one turn in the session. Prometheus learns of it from the frames
the bridge already broadcasts for that session:

- turns in a session **run one at a time** (the bridge holds a per-session lock), so every `chat_delta`, `chat_discard`
  and `error` for the session belongs to the turn that holds it. A queued turn sends `agent_state` `thinking` and
  `agent_progress` pulses while it waits, but no text;
- a turn's `message_id` is the one on its first `chat_delta`, or on its `chat_done` for a turn that never said a word.
  The stream binds to a reply by that id, never by `agent_state` (which carries none) and never by `agent_progress`
  (a queued turn pulses too);
- its text is exactly what its `chat_delta` frames carry;
- it **ends** with its own `chat_done` (matching `message_id`), an `error` for the session while it is the running
  turn, or the session's last open turn closing: `agent_state` `thinking` counts a turn in and `idle` (sent in a
  `finally`, so even a turn cancelled by a shutdown sends it) counts one out, and only the count reaching zero ends a
  reply this way. So a queued turn's frames never end the running one. The count never goes below zero (a turn that
  started before Prometheus was listening sends an `idle` with no `thinking`).
- a `chat_done` while no turn is open is not a reply (a finished desktop task sends one, with a `computer:` id) and
  binds nothing.
- `agent_state` `thinking` still matters to a waiting stream: once a turn has started, `wait` no longer applies, so a
  turn that runs tools for minutes before its first word is still the reply.

Replies are held by `(session_id, message_id)`, never by `message_id` alone: ids are `asst-<milliseconds>`, easy to
guess and able to repeat across sessions.

Which reply the stream speaks:

1. **`message_id` given** (from a `chat_delta` frame): that reply in this session, if it is still running or ended
   less than 120 s ago. Otherwise the stream ends at once with `done` / `no_reply`.
2. **A turn running in the session** (at least one open by the count): the running one, from its first word. If it
   has sent nothing yet, the stream binds to the first `message_id` that arrives, which is the running turn's.
3. **Otherwise:** the next turn to start in the session, waiting up to `wait` seconds (query, default 30, 1 to 120)
   for it to start. None starts: `done` / `no_reply`.

The race-free order for an app is: open the stream, then send the message. Nothing of the reply is lost, because
Prometheus holds a running reply's text from its start. Two cautions:

- **The session must already be the device's.** A stream only reads, so it never claims an id: a chat-only device that
  opens a stream on an id it has not created gets 404. Create the session first (`POST /api/sessions`), or open the
  stream after the first send.
- **A turn already running is the one spoken.** If something else is answering in that chat (a background task's
  result), the stream speaks that. An app that must speak exactly its own reply opens the stream after the first
  `chat_delta` of it and passes that `message_id`.

When the turn is stopped (`chat_done` with `interrupted`), the stream stops at once and ends with `done` /
`interrupted`. A failed turn (an `error` frame) ends it with `done` / `failed`; a turn that ends any other way (only
`agent_state` `idle`) ends it with `done` / `ended`. A discarded round (`chat_discard`) drops what was not yet spoken
past `keep_chars` and is passed on as a `discard` line.

Closing the connection is how an app stops the speech without stopping the turn (the person started talking over it):
Prometheus stops synthesising for that stream.

Only turns that stream frames can be spoken: Beacon's WebSocket and `POST /api/chat/send`. `POST /api/chat` answers in
one piece and sends no frames, so its replies are not.

### 2.4 `POST /api/speech/speak`: any text, spoken

- **Body:** `{"text": "..."}`, 1 to 20,000 characters. Over: 413 `too_long` (the body is read with a cap, like an
  upload). Empty or only whitespace: 400 `text_required`.
- **Response:** the same stream as 2.3, cut by the same rules, with no `reply`, `discard` or turn endings.

This is what lets an app use the voice box as its text-to-speech source for anything on screen, such as reading an
earlier reply aloud.

### 2.5 The stream

`200`, `Content-Type: application/x-ndjson`, one JSON object per line, flushed as each is ready:

| `type` | Fields | Meaning |
|---|---|---|
| `start` | `version`, `mime` | The stream is open. Always first. |
| `reply` | `message_id` | Which reply is being spoken (2.3 only). Comes before its first phrase. |
| `phrase` | `index`, `start`, `end`, `text`, `audio` | One phrase. `audio` is the base64 WAV. `text` is what was spoken. `start`/`end` are offsets into the reply's text (or the given text). |
| `discard` | `keep_chars` | A round was dropped: of the phrases received before this line, don't play any not yet played whose `end` is past `keep_chars`. Prometheus sends none of them after it. |
| `keepalive` | | Nothing else was sent for 15 s. |
| `done` | `reason`, and see below | The last line. Exactly one per stream, unless the connection drops. |

`done.reason`:

- `complete`: everything was spoken. `truncated: true` when the 5,000-character cap stopped it (section 5).
- `interrupted`: the turn was stopped. The app should also drop phrases it has received and not yet played.
- `failed`: the turn failed. `ended`: the turn ended without finishing (only `agent_state` `idle`, as in a shutdown).
- `no_reply`: there was no reply to speak (2.3).
- `replaced`: a newer stream from the same caller for the same session took over.
- `revoked`: the device's token was revoked while the stream was open.
- `timeout`: the reply sent no new text for 10 minutes.
- `unavailable`: the voice box failed. Also `voice` (`unreachable`, `refused`, `rejected`, `failed`), `message` (a sentence
  for the person) and `resume_at` (where the unspoken text starts).

Offsets count Unicode code points, the same unit as `chat_discard`'s `keep_chars`. (In Swift: `unicodeScalars`.)

Before the stream starts, a request can still be refused with a normal JSON answer: 404 for a session that is not the
caller's, 503 `speech_unavailable` (section 7), 429 `speech_busy` (section 8), 400 `{"error": "bad_query", "detail"}`
for a bad `wait` or `message_id`. An unknown query parameter is refused by the daemon-wide check with its own shape,
`400 {"error": "unknown query parameter: …", "unknown", "accepted"}`.

## 3. Who may call

The same callers as chat:

- **The owner**: the global token, or an owner device.
- **A chat-only (scoped) device**: all four routes are added to `SCOPED_ALLOWED` in `web/route_access.py`, and to
  the list pinned in `tests/test_route_access.py`.
- **A daemon run with auth off** (empty token): open, like every other route.

The voice settings routes (section 11) are the exception: the owner's only.

The limits are chat's:

- A scoped device can stream only a session it owns. The session path guard in `web/server.py` already answers 404
  for any other id ("not yours" is "not there"), before the handler runs; the stream route reads, so it never claims a
  new id.
- The reply text comes only from frames the bridge already sends for that session. The route reads no history and
  nothing a scoped device could not already see in its own chat.
- Transcription and `speak` belong to no session. Like sending a chat message, any paired device may use them, within
  the limits in section 8.
- **A revoked token's streams end at once** (`done` / `revoked`). Authentication happens when a stream opens, so
  without this a revoked owner device would keep hearing a reply; the speech route registers with the device store's
  revoke listener, as the bridge does for its sockets.

## 4. The `speech` capability

The `subscribed` ack's `server_capabilities` gains `speech` when a voice box is configured for speech-to-text or
text-to-speech: `stt.url` / `tts.url` (or `whisper.url`) in `prometheus.yaml`, or an approved piece. It says what is
configured, not that the box answers right now, the same as `voice_input`. Which half works, and whether it answers, is
`GET /api/speech`.

An older daemon sends no `speech`, and an app keeps its on-device voice and recognition, exactly as today. An app
should show OAra Voice as a voice source only when it sees `speech`.

## 5. Cutting phrases

Modelled on OAra Voice's own phrase chunker. Pure code: text in, phrases out, no clock and no I/O.

1. **Code blocks are never read.** A fenced block (```` ``` ```` or `~~~`) becomes the phrase "Code block skipped."
   Several in a row with only blank space between them are one. No cut lands inside a fence. An unclosed fence holds
   until it closes, or until the reply ends (then it is skipped like a closed one).
2. **A sentence end** cuts: `.` `!` `?` `…`, with any closing quote or bracket, then whitespace. A decimal (`3.5`) has no
   space after the dot, so it never cuts. It does not cut after a few common abbreviations (`e.g.`, `i.e.`, `Mr.`,
   `Mrs.`, `Ms.`, `Dr.`, `vs.`, `St.`) or after a list number at the start of a line (`1.`).
3. **A line break** after text cuts, so headings and list items are their own phrases.
4. **A tool call** cuts: whatever was said before the tool starts ("Let me check.") is spoken while the tool runs.
5. **A clause end** (`,` `;` `:` then whitespace) cuts once the phrase has enough words: 3 for the first phrase (the
   time to the first word is what the listener feels), 6 after that.
6. **The longest phrase is 200 characters.** Past that, the cut is at the last whitespace before 200, or at 200 when
   there is none.
7. **What is spoken** is the phrase with markdown taken out: heading `#`s, emphasis `*` `_` `**` `__`, inline code
   backticks, quote `>`, list bullets and numbers. A link `[text](url)` is its text; a bare URL is "link". A phrase that
   is empty after this is not spoken.
8. **At most 5,000 characters are spoken per reply** (about five minutes). Then one phrase, "The rest is too long to
   read aloud.", and the stream ends `complete` with `truncated: true`.
9. **When the reply ends**, what remains is the last phrase.

Phrases are synthesised one at a time, in order, while cutting goes on; each is sent the moment its audio exists. So
phrase 1 is being spoken on the phone while phrase 2 is on the voice box and the model is still writing phrase 3.

## 6. OAra Voice: configuration and health

### 6.1 Configuration

Nothing new. The speech route uses the voice box `infra/voice_remote.remote_settings` resolves for each half, in the
order already in the pieces contract (section 10 there):

1. `stt.url` (or `whisper.url`) and `tts.url` in `prometheus.yaml`, with the key in the env file under
   `api_key_env` (default `PROMETHEUS_STT_API_KEY` / `PROMETHEUS_TTS_API_KEY`);
2. else a voice box the owner approved by its address, with its key only on loopback or a mesh VPN address.

`tts.model`, `tts.voice` and `timeout_seconds` apply as they do today. The box serves WAV (16-bit mono), so WAV is
what the stream carries.

### 6.2 Health

- **Check:** `GET /health` at the box's root, then `GET /v1/models` to tell a refused key from a healthy box: the
  same order as `oara doctor`'s Remote STT/TTS row (`voice_remote.probe_urls`), but async and with 3 s for the whole
  check, not per request. One check runs at a time per half; callers who arrive meanwhile share its answer.
- **When:** only when asked. `GET /api/speech` checks a half whose last result is older than 30 s. Every real call
  also counts: a failure marks the half down at once, a success marks it up.
- **What changes a half for everyone.** Only `unreachable` and `refused`, which are about the box or its key. A
  `rejected` or `failed` ends that one request and is logged; nothing else changes. Otherwise any paired device could
  switch a half off for every device by sending audio or text the box refuses. A bad model or voice name therefore
  costs one failed request per stream, each telling the app why.
- **What a check cannot see.** A key refused only on the audio routes: a `refused` seen by a call is not cleared by a
  check; it refuses new streams for 30 s and then lets a call try. A check that began before a call answered never
  overwrites the call's answer. The record is per box, model, voice and key, so changing any of them starts afresh.
- **Kept apart from the chat notices.** The speech route has its own request code and its own record of which half is
  down. It never calls `transcribe_remote` / `synthesize_remote`, whose failures log "falling back to the local
  engine" and move the "isn't answering" lines Telegram and the `tts` tool send (`voice_remote._down`). It reuses only
  the settings: URL, key, model, voice and timeout.
- Every failure leaves one log line: WARNING for unreachable, ERROR for refused or rejected, naming the box's
  redacted URL and never its key.

There is no background watcher in this version. When the pieces contract's 30 s watcher is built (its section 9), the
speech route reads its state instead.

## 7. When the voice box is down

Prometheus says so plainly and stops. It never falls back to this computer's own piper, espeak or Whisper for the
speech route: the phone's own voice and recognition are better and closer, and a quiet swap would hide the outage.
This is a deliberate exception to the pieces contract's fallback order (its section 9), which is about Prometheus's
own voice surfaces; here the device asking has a better fallback than the daemon.

| When | What the app gets |
|---|---|
| No box is configured for the half | 503 `{"error": "speech_unavailable", "voice": "not_configured", "message": "No voice server is set up."}` |
| The half is down and a check made less than 30 s ago failed, or a call's `refused` is under 30 s old | 503 with `voice` `unreachable` / `refused` and its sentence |
| The half is down only because a call could not reach the box | a check first (at most 3 s); refused only if it fails |
| A phrase fails mid-stream | `done` / `unavailable`, with `voice`, `message` and `resume_at` |
| A transcription fails | 503 with its `voice` (`rejected` / `failed` too: about that request only) |

The sentences: "The voice server isn't answering.", "The voice server refused its key.", "The voice server rejected
the request.", "The voice server sent an answer that could not be used." The app finishes the job on the device (it has the reply's text from its `chat_delta` frames, and the
recording it just sent) and tells the person once, in its own words, for example: "The voice server isn't answering,
so this phone's voice is reading the rest." One failed phrase ends synthesis for that stream; nothing is retried
quietly. The next stream tries the box again once its 30 s are up.

## 8. Limits

- Upload: the `/api` body cap (2 MB) and `gateway.media`, whichever is smaller. Compressed audio (m4a, ogg/opus) fits
  minutes of speech.
- `speak` text: 20,000 characters. Spoken per reply or text: 5,000 characters. Phrase: 200 characters.
- A caller is a device (by its id) or the global token. With auth off, every caller is the same caller. A newer reply
  stream from the same caller for the same session replaces the older one (`replaced`).
- At most 2 streams or transcriptions at once per caller, and 4 at once from devices that are not the owner's; past either, 429
  `speech_busy`. The owner (the global token or an owner device) is never refused because of other devices' streams.
  The voice box is one GPU model, and four listeners is already more than one household.
- A reply that sends no new text for 10 minutes ends the stream (`timeout`). Long tool calls are fine; a lost turn is
  not.

## 9. How it is built

New module `src/prometheus/speech/`:

- `phrases.py`: the cutter (section 5).
- `voice.py`: the voice box client for the route (WAV bytes in and out, a `VoiceUnavailable` with its reason) and the
  health record (section 6.2). It reuses `voice_remote`'s settings, key handling and `probe_urls`, with request and check code of its own.
- `replies.py`: holds each session's running reply from the frames the bridge broadcasts, and the last finished one
  for 120 s; a stream follows one reply's events in order.
- `stream.py`: cutter plus one synthesis worker per stream, giving the NDJSON lines.

`src/prometheus/web/speech_routes.py` has the four routes. Outside the new module, the changes are small:

- `web/ws_server.py`, two small hooks (other work is going on in that file, so nothing more):
  - `broadcast()` hands each frame to the observers the launcher registers. It is the first thing `broadcast()` does,
    before its early return when no WebSocket client is connected, so an app on REST alone is still heard. An
    observer is synchronous and never blocks; the hook still catches and logs anything one raises, because a raise
    there would roll the turn back.
  - `_server_capabilities()` adds `speech`.
- `web/launcher.py` registers the reply holder on the bridge and the revoke listener on the device store;
  `web/server.py` registers the routes; `web/route_access.py` lists them.

PRs, red tests first, each with an independent review (two for the routes, which touch auth and networking):

1. This design note.
2. `phrases.py`.
3. `voice.py`, against a fake voice box built from the box's contract (wav out, `{"text"}` in, bearer key, `/health`
   without auth).
4. `replies.py` and `stream.py`, driven by frames recorded from a real `WebSocketBridge` turn.
5. The routes, the capability, the two hooks, the reference docs and the CHANGELOG.

## 10. Decisions settled here

Settled with the charter's principles (safer option, capability gating, smallest change):

- **D1. The app pulls the reply's speech over HTTP, per session.** Not pushed as WebSocket frames: that keeps
  `ws_server.py` to two hooks, and a scoped device's access rides the existing session guard instead of a new check.
- **D2. NDJSON with base64 WAV.** One request per reply, readable with a plain streaming HTTP client, no new
  dependency. Base64 costs a third more bytes on phrases that are a few seconds long.
- **D3. The voice box only, never the daemon's own engines.** Falling back is the app's job, said plainly (section 7).
- **D4. Transcription returns text; the app sends it.** A spoken turn then goes through `/api/chat/send` like a typed
  one. Leading whitespace and `/` are removed until neither leads (so `"/ /reset"` cannot become `/reset`), so a transcript the app sends as it is never reads as a
  slash command (the WebSocket voice upload gets the same result from its `[Voice message, transcribed]` marker). This
  is a convenience, not a control: the app can send anything, and a scoped device's commands are limited by
  `SCOPED_SLASH_COMMANDS` whatever it sends.
- **D5. `speech` means configured, not answering**, like `voice_input`. Answering is `GET /api/speech`, and in the
  stream itself.
- **D6. No background health watcher.** A check on demand, kept 30 s, plus every real call. One check at a time.
- **D7. One failure ends synthesis for the stream.** No silent retries; `resume_at` lets the app carry on. One failed
  call does not refuse later streams for 30 s on its own: a new stream checks the box first.
- **D8. WAV only**, because that is what the voice box serves.
- **D9. Code blocks are announced, not silently dropped**, so a listener knows something was left out.
- **D10. `speak` exists** so an app's swappable voice source can read anything aloud, not only a reply as it streams.
- **D11. The newest stream wins** per caller and session; two per caller; four from devices other than the owner's,
  and the owner never waits on them.
- **D12. Offsets in code points**, matching `chat_discard`.
- **D13. The reply's text comes only from frames the bridge already sends** for that session.
- **D14. A reply is a turn**, bound by the first `message_id` its text or `chat_done` carries and held by
  `(session_id, message_id)`; it ends on its own `chat_done`, an `error` while it runs, or the session's open-turn
  count reaching zero. `agent_state` frames carry no id, so they only count turns and lift the `wait` limit; ending
  on the first `idle` would let a queued turn's frames end the wrong reply.

## 11. Voice settings: `GET` / `PUT /api/speech/settings`

The owner's apps show and change the voice box's runtime settings: the speech-to-text model, the text-to-speech
engine, the voice, the speed, the silence threshold and the silence gate. The daemon owns the box, so they pass through it
(`speech/settings.py`, `web/speech_settings_routes.py`); no app talks to the box. Nothing is stored in the daemon: the
box holds its settings, and the next read shows what it holds. A preview is `POST /api/speech/speak`, which sends no
voice of its own, so it is heard with what the box now holds.

```json
{"version": 1,
 "current": {"stt_model": "large-v3-turbo", "tts_engine": "kokoro", "voice": "af_heart", "speed": 1.0,
             "silence_threshold": 0.5, "silence_gate_rms": 32.0},
 "options": {"stt_models": ["large-v3-turbo"], "tts_engines": ["kokoro"], "voices": ["af_heart", "..."],
             "speed": {"min": 0.5, "max": 2.0}, "silence_threshold": {"min": 0.1, "max": 0.9},
             "silence_gate_rms": {"min": 0.0, "max": 1000.0}},
 "fixed": ["stt_model"]}
```

`PUT` takes any of the six `current` fields (Beacon sends one at a time) and answers with the same record plus
`changed`. Unknown fields, wrong types, names outside `[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}`, and numbers outside the
ranges are a 400 that never reaches the box; a value equal to the current one is not sent.

- **Owner only.** Both routes are in `route_access.OPERATOR_ONLY`: the settings are the same for every device, so a
  chat-only device gets `403 operator_only`.
- **Which box.** The one the speech route speaks with: `tts`'s, else `stt`'s, with its key and timeout. The box's own
  routes are `GET`/`PUT /v1/settings` and `GET /v1/voices` (the OAra voice plugin's settings surface).
- **Loopback by default.** A box whose address is not this computer's own is refused (`403 remote_box`) unless
  `speech.settings.allow_remote: true` (docs/design/extension-hooks.md, invariant 2).
- **The silence threshold** is the box's voice-activity threshold (its speech probability), which decides where
  speech ends in hands-free listening.
- **The silence gate** (`silence_gate_rms`) is a separate knob: the box's level gate in front of speech-to-text (RMS
  of 32768 full scale, 0 to 1000, 0 turns it off). A clip quieter than it is treated as silence and not transcribed.
  A box that reports no gate shows `null` with the default range.
- **Audit.** Every `PUT` that changes something, and every refused or failed one, writes one security-audit row
  (`speech.settings`): ALLOW with the fields and values the box took, DENY with the refusal code and the field names
  only. The row names the caller. A `PUT` that changes nothing writes none.
- **The speech-to-text model is fixed** by the box (its whisper server runs the model it started with): shown, with
  itself as the only option, and a change is `409 stt_model_fixed` without reaching the box.
- **`tts.voice` in prometheus.yaml** is sent with every phrase, so it wins over the box's voice: it is shown as the
  current voice and a change is `409 voice_pinned`, rather than taken by the box and never heard.
- **The box's refusals** are passed on by code (`engine_not_running` 409, `unknown_voice` 400, ...) in the daemon's own
  words; the box's text is never passed on (it can name its servers' addresses), nor are its warnings, which become
  one sentence. A box that is down or refuses its key is `503 speech_unavailable`, as in section 7; a box with no
  settings API is `501 settings_not_supported`.
- **Never in an answer:** the box's address, its key, or the variable that holds it. Every value from the box is
  checked for type, length and characters before it is passed on.

## 12. Not in this version

- Speech for other gateways (Telegram keeps its own voice replies), and for `POST /api/chat`, which sends no frames.
- Reading a stored reply by its row id (an app can use `speak`).
- Audio formats other than WAV; a voice chosen per device.
- Start/stop detection on the daemon: it stays on the device with the microphone, by the agreed design.
- Moving the desktop app onto this route (its own step, after this ships).
- The pieces watcher and `piece_status` frames.

## 13. Voice backends: `GET` / `PUT /api/speech/backends`, `POST /api/speech/backends/{id}/test`

The owner picks, from an app, where each half goes: an ordered list of backends per half, the first one that is up
used and the rest the fallback order. No YAML editing (`speech/backends.py`, `speech/backend_changes.py`,
`web/speech_backends_routes.py`).

- **Presets.** `oara_voice` (the voice box; default `http://127.0.0.1:8015`, its bridge), `openai_compatible` (a
  URL and a model, the OpenAI audio API), `elevenlabs` (text-to-speech only, at its fixed address: `POST
  /v1/text-to-speech/{voice}?output_format=pcm_24000` with `xi-api-key`, the PCM wrapped as WAV here). Plain HTTP; no
  vendor library.
- **Which source a half uses.** `stt.url` / `tts.url` (or `whisper.url`) in prometheus.yaml first: that half is then
  read-only here (`409 set_in_config`). Else the saved backends. Else an approved piece. A saved list, even one whose
  every entry the address rules refuse, is the owner's choice: a piece is not quietly used instead.
- **Stored.** Definitions in prometheus.yaml as one key, `speech.backends` (a JSON flow value), written with the
  verified text edit of `PUT /api/model`. Keys in the env file through `set_env_values` (the path subscription plans
  save their keys by), under a variable named from the daemon-minted id (`stt1`, `tts2`, ...). A
  request never names a variable. An id is never used twice (`speech.backends.minted` keeps the last number per
  half), and a backend whose `url` changes gets a new id: a variable is only ever paired with one backend at one
  address, so a stream or test still bound to the old one never carries the key meant for the new address. The env file is written first; a failed config edit puts it back. A backend left
  out of a `PUT` is removed with its key; a new id never inherits a key left under its variable.
- **Write-only keys.** `api_key` sets, `clear_key: true` removes, neither keeps. Answers carry `key_set` only, never
  the key or its variable. A changed `url` without a new key or `clear_key` is `409 key_for_other_host`: an old key
  never follows its backend to a new host. URLs are read back (these routes are the owner's), never with a login or
  query: one with either is refused when saved.
- **Loopback by default.** A URL is this computer's only when it names `localhost`, 127.x or `::1` itself; any other
  address or name (ElevenLabs included) needs `allow_remote: true` on that backend (`403 remote_backend`). A key over
  plain HTTP goes only to an address the URL itself names as this computer or a mesh VPN IP (`400 plaintext_key`):
  never a name, whose answer can change after it is saved (another network, a captive portal's DNS). A mesh VPN's
  names work over HTTPS. A backend whose address no longer passes is left out at use, with one ERROR. A server's
  error text is quoted in a log line only with its key, if it echoed it, taken out first.
- **One writer at a time.** A `PUT` is refused (`409 config_changed`) when prometheus.yaml changed between its
  reading and its writing (another route, a hand edit), so neither edit is lost silently.
- **The fallback order.** Each transcription, `speak` stream and reply stream starts on the first backend that may
  be used (`Voice.ready`): only `unreachable` and `refused` move down the list, never `rejected`, which is about the
  request. A backend never checked is checked first when another follows it. A stream stays on the backend it
  started on: a failure mid-reply ends it `unavailable`, as in section 7, and the next request moves on. Which one
  served is never hidden: `backend` and `fallback` on `GET /api/speech`'s halves, the transcription answer and the
  stream's `start` line. The daemon's own engines are still never a fallback here (D3).
- **Checks.** `GET /api/speech` checks down the list only as far as the first backend that is up. ElevenLabs is
  checked for reachability only, without its key (every keyed route costs credits); a refused key is learnt from a
  call or a test. `GET /api/speech/backends` checks nothing.
- **No proxy.** A saved backend's key never goes through a proxy variable, the system proxy or `~/.netrc`, on the
  speech route or on Telegram's and the tools' calls (`trust_env=False`).
- **The test route** makes one real request with the saved key (half a second of silence, or "Testing.") within
  15 s, and answers `{id, ok, state, message?, ms}` in this route's words; the server's own text is never passed on.
  The read-only `config` and `piece` rows are in both halves, so their test takes `?half=stt|tts`.
- **Elsewhere.** Telegram voice notes and the `tts` / speech-to-text tools (`voice_remote.remote_settings`) use the
  first saved `oara_voice` / `openai_compatible` backend of a half, between prometheus.yaml's url and a piece, with
  their own local fallback as before. ElevenLabs is the speech route's only.
- **The settings pass-through** (section 11) answers `501 settings_not_supported` when the backend in use is a saved
  one that is not `oara_voice`.
- **Owner only.** All three routes are in `route_access.OPERATOR_ONLY`.

The full client contract (fields, presets and every error code) is in the PR that added these routes.
