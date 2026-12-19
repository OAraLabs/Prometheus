- Added a studio-only device credential for OAra Studio. Only the master token can mint it, with
  `POST /api/devices {"studio_only": true}`. It may call the media and speech routes Studio uses
  (`GET /api/media/providers`, `POST /api/media/generate`, `POST /api/speech/speak`,
  `POST /api/speech/transcribe`) and nothing else. The WebSocket, `/acp` and loopback browser origins
  all refuse it.
  Its media generation is held to a daily estimated spend cap: `web.studio_device.daily_cap_usd`,
  default $5, with `image_usd` and `video_second_usd` estimates. A request over the cap answers 429
  before the provider is called.
