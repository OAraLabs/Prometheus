- LM Studio's small context window is now explained. LM Studio usually gives a model 8,192 tokens, and Prometheus's own
  instructions fill that, so replies came back empty or every message was refused as too long. Setup, `oara doctor` and
  the chat now say so, and say to set the model's context length to 24,576 or more in LM Studio. Once you do, the next
  message uses it: no restart. When LM Studio leaves out part of a long chat, the answer says that too. Prometheus also
  reads a server's context window again after the first reply, for a model that wasn't loaded at start, and believes the
  window a plain OpenAI-style server states.
