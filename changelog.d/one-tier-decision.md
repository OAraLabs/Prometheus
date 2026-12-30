- Router: a local model reached by a per-chat pick, a routing rule, the cheap model, the escalation or a
  `router.fallback` entry now gets its adapter tier the way the main model does: `adapter.model_tiers`, then the
  registry, then what its server says about tool calls, then `full`. Before, it always got `full`, also on llama.cpp and
  Ollama and for models the registry lists as `light`. A server is asked in the background when a route to it is used, so
  the first turn or two there can still run at `full`. Cloud routes are as before.
