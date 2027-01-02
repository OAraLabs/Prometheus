- Local servers: chat titles, conversation summaries, memory, picture descriptions and other short calls Prometheus makes
  for itself ask the model not to think first on vLLM, LM Studio, TensorFold and other OpenAI-style servers, as they
  already did on llama.cpp and Ollama. A thinking model used to spend their whole answer limit before its first word, so
  chats got no title and memories were lost. A server that refuses one of the two fields is asked again without it and
  keeps the other. Your own chats and coding runs, llama.cpp, and cloud services are asked exactly as before. An
  `openai_compatible` server at a public address counts as a cloud service, until you set `thinking:` for it.
- GEPA's judge gives a verdict on LM Studio and Ollama when its model thinks first. It used to spend its limit thinking.
