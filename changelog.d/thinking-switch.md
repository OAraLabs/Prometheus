- New setting `thinking: auto | on | off` for the main model (`model.thinking`) and for each saved home machine
  (`backends.<name>.thinking`). It works on llama.cpp, vLLM, LM Studio, TensorFold, Ollama and plain OpenAI-style
  servers, and a change counts from the next message, without a restart. `auto` is what each engine got before. Titles,
  summaries, memory and other short calls are always asked not to think. The old `suppress_thinking` line keeps working,
  and now also on the engines that ignored it: `true` turns thinking off in chats and leaves coding runs as they are.
- Prometheus finds out for each model whether thinking can be switched (`works`, `always_on`, `always_off`, `refused`) and
  says so. Finding out never loads a model or wakes a machine.
- New owner-only API: `GET` and `PUT /api/model/thinking`, `POST /api/model/thinking/check`, the same under
  `/api/backends/{name}/thinking`, and the same block in every row of `GET /api/backends` (capability `thinking_switch`).
