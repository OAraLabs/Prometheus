- Providers: `backends:` now accepts `vllm`, `lm_studio` and `openai_compatible` alongside `llama_cpp`, `ollama`
  and `tensorfold`, with an optional `api_key_env` on any backend other than `ollama`. They are probed with
  setup's own server identification, every served model id is listed in `available_models`, and vLLM LoRA adapters
  take their parent model's context window.
- Providers: one shared list of local providers now drives the backend registry, bot local-queue and spend
  accounting (including `lm_studio`, `tensorfold` and `openai_compatible`), worker routing, fallback and telemetry.
  An `openai_compatible` server on the internet still counts toward a bot's daily limit; one at a home address does not.
- Web: `GET /api/model` treats a blank saved `model.model` on a local server as "ask the server", so nothing is
  marked pending for a restart when provider, key variable and address match what is running. A name saved for llama.cpp
  or TensorFold is a hint and is not marked pending either.
