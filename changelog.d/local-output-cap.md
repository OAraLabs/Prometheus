- Providers: a reply on your vLLM, LM Studio or TensorFold server can now use up to 16,384 tokens when the server reports
  its context window, for a model Prometheus has no own figure for. It was 4,096 whatever the window, so a tool call that
  writes a long file was cut off and lost. The limit is never more than a quarter of the window, a long conversation
  lowers it, and conversations are not summarised any sooner than before. Without a reported window it stays at 4,096;
  that includes coding runs, and the terminal chat and workers on vLLM and LM Studio. llama.cpp, Ollama, cloud models,
  `max_output_tokens` and a route's `max_tokens` are as before.
- Agent: when a reply is cut off at the output limit while it writes a tool call, you now see that. The turn used to end
  as if it had finished, with the model's own "done" or with half a call shown as the answer. The model is still asked to
  send the call in smaller pieces first; the note appears when nothing made up for it. A turn that ends on such a note
  answers `finish_reason: length` on the `/v1` API.
- Agent: two kinds of cut-off tool call ran with half their content, so a file could be written half and reported as
  done: calls in Qwen's XML style, and calls whose JSON the server had completed itself. They are now recognised and not
  run.
