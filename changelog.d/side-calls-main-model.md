- Memory: summaries of long chats now work on vLLM and on cloud models. They were sent the model name `default`.
  vLLM refuses a name it does not serve (404), and so do the cloud APIs, so on those the summaries of long chats
  failed; llama.cpp ignores the name. Summaries now use the model your chats use, and follow it when it changes. On a
  cloud model they now use some tokens, which they did not while they failed. A model named in `context.summary_model`
  is still used instead.
- Memory: after three failed summaries, summarising now tries again after 5 minutes. It used to stop until Prometheus
  restarted.
- Learning: GEPA skill variants were also sent the model name `default` (the template's `learning.gepa_model`), so on
  vLLM every one failed. They now use the main model; a model named in `learning.gepa_model` is still used as it is. A
  proposal records the model that wrote it.
