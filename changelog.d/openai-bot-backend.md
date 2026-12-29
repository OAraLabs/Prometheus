- Bots: a bot with `model.backend: openai` runs on OpenAI. The live OpenAI provider calls itself `gpt`, so the check
  refused every such bot with "refusing to run on mismatched backend", while `backend: gpt` worked. Nothing else about
  which backend a bot may run on changes.
