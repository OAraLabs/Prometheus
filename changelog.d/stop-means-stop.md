- Chat: Stop means stop. A message sent while a turn runs waits for its own turn, and after Stop it no longer starts
  by itself: it stays in the chat, not answered, until you send it on with one tap (`POST /api/chat/send-on`, WS
  `send_on`). Stopping one chat leaves the others alone. Before, a waiting message started a new turn about a tenth of
  a second after Stop.
- Chat: clients are told how many messages are waiting, so Beacon can show "1 message waiting": a `turn_waiting`
  frame, `waiting: true` on the message's echo, and `GET /api/sessions/{id}/waiting`. `POST /api/chat/interrupt` and
  `interrupt_ack` say how many messages Stop held (`held`).
- Local models: the newest message comes first. A message sent mid-turn is no longer shown to the turn running ahead
  of it, and its own turn reads it last instead of buried above the other turn's work (llama.cpp then continued that
  work). When the turn before used tools, the newest message carries a short note to answer it first and to pick
  earlier work up only when asked; "continue" still resumes. Only what a request carries changes, never the stored
  chat. Cloud models are sent exactly what they were sent before.
- Local models: when the divergence check says "diverged" three times in a row, the chat shows one line, "This may
  have gone off track. Stop it, or let it carry on." It stops nothing. Before, it only wrote to the log. Cloud models
  get no such line.
