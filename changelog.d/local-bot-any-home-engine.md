- Bots: a bot with `model.backend: local` runs again when the main model is vLLM, Ollama, LM Studio, TensorFold or an
  `openai_compatible` server at a home address. Before, `local` matched llama.cpp only, so switching the main model to
  another of your own servers made every such bot fail with "refusing to run on mismatched backend". `local` still
  refuses cloud providers and an `openai_compatible` server on the internet or with no known address. A bot that names
  one engine (`backend: vllm`, `backend: llama_cpp`) or one address (`model.base_url`) still runs only there.
