- Chat: when a reply fails with a server error while another message waits, the waiting message stays in the chat and
  is answered next. Before, it could be removed with the failed reply's own rows, and its turn answered the first
  message again. Only the failed reply's own rows are removed; every message sent while it ran is kept, in order.
- Chat: Stop keeps the part of the reply already shown when another message is waiting. Before, that part was kept
  only when nothing was waiting. It goes before the waiting message, so a send-on still answers the waiting message.
