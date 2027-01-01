- Local servers: an error a server reports after its reply has begun is shown instead of skipped. The reply used to stop
  with nothing said, and on TensorFold, which reports "this chat is too long" that way, every later message failed.
- vLLM: "this chat is too long" is recognised again, so the chat is shortened and answered.
- Memory: when the model runs out of room before its first word, the messages are read again at the next pass. Their
  memories used to be lost.
- Chats are no longer kept short, or refused, after a server was briefly running with a small context window: before
  shortening a chat for that reason, Prometheus asks the server for its window again.
