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
