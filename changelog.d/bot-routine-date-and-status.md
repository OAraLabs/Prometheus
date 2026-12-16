- Bots: stamp every bot routine tick with the current local date and time in
  `gateway.cron_timezone` so persistent routine sessions write today's dated files instead of
  reusing a stale date from prior runs, and populate `last_run_at`, `last_status`, and
  `last_routine` on `/api/bots` and `/api/bots/{bot_id}` from `BotRunner`'s run history.
