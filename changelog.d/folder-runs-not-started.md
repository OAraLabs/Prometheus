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
