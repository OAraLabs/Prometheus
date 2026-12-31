- Memory: conversation summaries work on vLLM again. They were sent the model name `default`, and vLLM refuses a name it
  does not serve (404), as do other servers and cloud APIs that look the name up; llama.cpp ignores the name. Summaries
  now use the model your chats use, and follow it when it changes. A model named in `context.summary_model` is still
  used instead.
- Memory: after three failed summaries, summarising now tries again after 5 minutes. It used to stop until Prometheus
  restarted.
- Learning: GEPA skill variants were also sent the model name `default` (the template's `learning.gepa_model`), so on
  vLLM every one failed. They now use the main model; a model named in `learning.gepa_model` is still used as it is. A
  proposal records the model that wrote it.
