- Security: Google's newer API keys (they start with `AQ.`) are hidden in logs, kept chats, the permission audit log,
  approval prompts, handoff briefs and error messages, as the older `AIza` keys are. The audit log also keeps no part
  of a credential that has a dot in it (a JWT, a `ya29.` token) after a label such as `token=`. A key put in
  `api_key_env` by mistake is no longer printed by `oara doctor`, start-up errors, the model commands, worker starts,
  a saved machine's status or the image and video tools.
