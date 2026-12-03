# Record a Skill

Demonstrate a workflow once; Prometheus writes the skill. Two producers
feed one funnel, with different trust levels:

| Producer | Signal | Model needed | Trust |
|---|---|---|---|
| **Browser recording** (Live DOM path) | DOM events with full element context — deterministic ground truth | none | lands as a **draft** the owner approves (after the quality gate) |
| **Video ingestion** (screen recording / YouTube) | frames + narration interpreted by a vision model | a VLM from `config/model_registry.yaml` | always lands as a **draft** requiring human review in Beacon |

Both producers converge on the same funnel: structured workflow actions →
deterministic quality gate → SKILL.md synthesis → a **draft** in
`skills/drafts/`. Nothing is served until the owner accepts it: Accept
persists it through `SkillCreator.persist_skill_content()` (frontmatter
validation, no-overwrite, `skill_created` signal) into `skills/auto/`, and
the live `SkillRegistry` is reloaded so the running agent can use it from
then on. Beacon's Drafts list shows what is waiting; Activity and the
Config→Skills tab pick up the skill once it is accepted.

## The Live DOM path (phase 1)

> **Not distributed yet:** this repository ships the daemon side of this
> path — the pipeline below and its upload endpoint. The browser recorder
> extension that captures the DOM trace is not published, so step 1 is
> not something you can do from a public install today.

1. Install the recorder extension (SkillForge Live, `chrome://extensions`
   → Load unpacked). Its upload endpoint defaults to the local daemon:
   `http://127.0.0.1:8005/api/learning/live-upload`. If your daemon has a
   web API token, paste it in the extension's settings panel (gear icon).
   Better, give the extension an **upload-only** credential instead of the
   owner token: `POST /api/devices` with the master token and
   `{"name": "recorder", "upload_only": true, "extension_id": "<the
   extension's id>"}` returns a token that can upload a recording and do
   nothing else (it cannot chat, read skills or accept a draft), and
   registers the extension's `chrome-extension://<id>` origin. Revoking the
   device (`DELETE /api/devices/{id}`) drops both.
2. Record: Start Recording → do the workflow → Stop → Send to Prometheus.
3. The daemon runs the deterministic pipeline
   (`prometheus/learning/live_recorder/`): noise filtering, input
   merging, click+type grouping, event→action mapping, parameter
   detection (typed values become parameters; passwords are masked at
   capture time and never leave the browser unmasked).
4. The **quality gate** (five structural checks: app consistency, action
   distribution, consecutive duplicates, 3–50 viable steps, parameter
   sanity) rejects broken recordings with a 422 the extension surfaces.
5. Optional **step verification** (`learning.live_recorder.verify_steps`,
   default on): the configured local model reviews the extracted steps
   for gaps/duplicates/misordering via the provider layer. Advisory —
   it blocks persistence only on `poor` quality with critical issues,
   and degrades to a no-op when no model is reachable.
6. The upload answers `status: "draft"` with a `draft_id`. Review it in
   Beacon's Drafts (optionally redline it), then Accept
   (`POST /api/learning/skill-drafts/{id}/accept`, owner only) or Reject.

Nothing leaves the machine: the trace goes browser → your daemon, and the
DOM path needs no model at all.

Everything a recording contributes to the skill — typed values, labels, page
titles, URLs, selectors, parameter names — is written as JSON inside inline
code (`` `"Ada Lovelace"` ``). A value can hold anything a page or a user put
in it, including line breaks and backticks; rendered this way it stays on one
line and can never open a code block, a heading or a list in the skill. The
skill then passes the same code scanner every machine-written skill does.

Every upload is archived under `~/.prometheus/data/recordings/<id>/`
(events, screenshots, extracted actions, gate + verification results)
for provenance and future training-data use.

## Video ingestion (phase 2)

```bash
# local recording or YouTube URL
oara daemon &  # or call the pipeline from your own code
python -c "..."      # see prometheus/learning/video_ingest/pipeline.py
```

The pipeline: download (yt-dlp) → frame extraction (ffmpeg, 2fps,
1280×720) → optional narration transcript (faster-whisper, the `voice`
extra) → SSIM keyframe selection → per-keyframe vision digest → action
extraction (tooltip filtering, target normalization) → the same funnel
as the DOM path.

**The VLM is a config dial, not a code path.** All model calls go through
the provider layer; the model comes from `learning.video_ingest.
vision_model` (same shape as the top-level `model:` block) and must be a
`config/model_registry.yaml` entry whose `capabilities.vision.supported`
is true (e.g. `gemma-4` with an mmproj). The pipeline refuses to run a
text-only model unless forced. As open VLMs improve, quality improves by
editing config — not code.

**Keyframes stay on your machine by default.** A keyframe is a picture of
the recorded screen. With no `vision_model` set, video ingestion uses the
local model the template names (`llama_cpp` at `http://localhost:8080`). If
you point it at a hosted model (a cloud provider, or a server outside your
own network), every keyframe is uploaded to it, and Prometheus says so: a
WARNING at boot, a `Video ingest` row in `oara doctor`, the destination named
in the `POST /api/learning/video-ingest` answer (`frames_go_to`), and a
WARNING line from `oara ingest-video`.

Vision output is *interpretation, not ground truth* (SkillForge's real
corpus accuracy was 56%, dominated by hallucinated steps), so
vision-derived skills **never** auto-persist. They land in
`~/.prometheus/skills/drafts/` and appear in Beacon for redline review:

- `GET  /api/learning/skill-drafts` — list pending drafts
- `GET  /api/learning/skill-drafts/{id}` — content + provenance
- `POST /api/learning/skill-drafts/{id}/accept` — persist through the
  standard auto-skill path (optionally with edited content). If a skill
  with the draft's name is already served, the answer is **409** naming it
  and the draft stays pending; accept again with `{"replace": true}` to
  serve the draft under that name instead, or rename the draft. A replace
  archives auto skills only: every auto skill file serving that name goes
  to `skills/auto/archive/`, and the draft is written in its place. A
  builtin skill, or one of your own in `~/.prometheus/skills/`, is never
  archived or changed; the draft is served instead
- `POST /api/learning/skill-drafts/{id}/reject` — archived to
  `drafts/.rejected/`, never deleted

A browser recording (and a teacher-escalation skill) whose name is already
served is not written either: it becomes a draft here too — the upload
answers `"status": "draft"` with its `draft_id` — so a person decides
between replacing and renaming. Nothing machine-written replaces a live
skill on its own.

## The new-VLM ritual: bakeoff before enablement

Before pointing video ingestion at a new vision model, score it against
an annotated session corpus (videos + hand-written golden SKILL.md
files; the SkillForge corpus is not published, so point `--corpus` at
your own):

```bash
oara bakeoff-vlm \
  --corpus ~/projects/skillforge \
  --model gemma-4 --base-url http://localhost:8080 \
  --output ~/bakeoffs/gemma-4.json
```

Each video is run through the full pipeline and its generated skill is
diffed against the golden skill with **hallucination-penalized accuracy**
(`matched / (expected + hallucinated)`) — inventing steps can never buy
score. The command exits nonzero below `--threshold` (default 75%), so
it can gate a config change in CI or a script.

## Config reference

```yaml
learning:
  live_recorder:
    enabled: true        # POST /api/learning/live-upload
    verify_steps: true   # model second-pass review (advisory)
  video_ingest:
    enabled: false       # phase 2 producer; needs a vision-capable model
    vision_model:        # same shape as the top-level `model:` block
      provider: llama_cpp
      base_url: http://localhost:8080
      model: gemma-4
```
