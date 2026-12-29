- Providers: for what Prometheus sends it, an `openai_compatible` server counts as local by its address: local on this
  computer, your home network or your tailnet, hosted at any other address or none. Bots, the fallback, the system
  prompt, idle wiki synthesis and GEPA share this rule, so `anatomy.include_in_hosted_prompt`,
  `sentinel.wiki_synthesis_allow_hosted` and `learning.gepa_allow_hosted` apply to a server on the internet.
  llama.cpp, Ollama, LM Studio, vLLM and TensorFold are unchanged.
