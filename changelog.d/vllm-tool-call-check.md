- Providers: Prometheus now finds out whether tool calls work on your own vLLM, LM Studio, TensorFold or
  `openai_compatible` server by trying one with a made-up tool, in the background (a coding run or a worker
  tries before it starts; `--once` and `--route` chats don't try). A model the registry doesn't list
  (any fine-tune) then gets adapter tier `light` when the call works. Before, it always got `full`, which adds "respond
  ONLY with a JSON object" to the system prompt although the server already reads the model's own calls. It asks again
  when the server comes up late, restarts or serves another model, and a new answer is used from the next turn. The
  cloud providers and `openai_compatible` servers outside your home network are never asked. `adapter.model_tiers` and the
  registry still decide first.
- Providers: when tool calls don't work on such a server, the log says so once, and `oara doctor` says so with what to
  check (on vLLM: `--tool-call-parser`).
- Adapter: tier `light` leaves the system prompt unchanged for every model on an OpenAI-compatible server. Before, a
  model with "gemma" in its name still got a list of the tools and a JSON example. Gemma on llama.cpp and Ollama is as
  before.
