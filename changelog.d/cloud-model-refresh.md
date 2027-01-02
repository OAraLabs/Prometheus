- Claude: `/claude` now uses Claude Haiku 5.5 when nothing names a model, and the shipped config names it too. A
  config that names `claude-haiku-4-5` keeps it, and so does a chat that picked Haiku 4.5 by name; it is still
  offered. Haiku 5.5 thinks before it answers and costs more past a 100K-token prompt.
- Claude: Opus 5.6 and Sonnet 5.6 can be picked, and their use is priced. Opus 5.6 works only on an Anthropic account
  with 30-day data retention; without it, Anthropic refuses every request, and the chat shows Anthropic's own reason.
- Gemini: gemini-4-carbon, gemini-4-neon, gemini-4-hydrogen and gemini-helium can be picked. The default is still
  gemini-3.5-flash-lite. gemini-3.8-flash is priced at Google's 2027 rate ($1.50 / $7.50 per million tokens), and so
  is gemini-2.5-pro, which Google now answers with gemini-3.8-flash. Both used to be counted at less than they cost.
- Qwen: `/qwen` now uses qwen4-max when nothing names a model. It is cheaper than qwen3.8-max, which is still offered.
  qwen3.8-flash is priced at $0.47 per million output tokens (was $0.48), and qwen3.7-plus is now priced at all.
- GLM: glm-5.4 can be picked, on pay as you go and on the GLM Coding Plan. The default is still glm-5.3.
- OpenAI: the GPT-6 models (gpt-6-luna, gpt-6.1-terra, gpt-6.2-sol, gpt-6.3-astra) are priced when a config names
  one, but none is offered yet: each needs a tool-call test first. gpt-5-nano, which OpenAI shut down on 11 December
  2026, is still listed, so a chat that saved it keeps it.
- Context: Claude Opus 5.6, Sonnet 5.6, Haiku 4.5 (as `claude-haiku-4-5-20251001`), Gemini 4, qwen4-max, glm-5.4 and
  the GPT-6 models are budgeted at their own context windows, never above `context.cloud_default_limit`. Before, they
  got that default with a warning, which is five times Haiku 4.5's real window. The short name `claude-haiku-4-5`
  still gets the default; set `context.model_overrides.claude-haiku-4-5.effective_limit: 200000` for it.
- The setup menu names the models it offers: Claude 5.5 and 5.6, Qwen 4 Max, MiMo V2.6.
