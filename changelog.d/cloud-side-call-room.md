- Cloud models: chat titles, conversation summaries, memory and other short calls Prometheus makes for itself get
  1,024 more reply tokens on a cloud model that thinks before every answer, as they already do on a local model that
  can't stop thinking. A title asks for 24 tokens, and such a model used to spend them all thinking, so the chat got no
  title. It counts for the models whose makers say they always think (Kimi K3 on Moonshot and Kimi Code, Gemini 3 and 4,
  glm-5.4, qwen4-max, gpt-6.2-sol), and for any other cloud model once one of its replies has come back with thinking.
  Nothing else in the request changes, and your own chats are asked exactly as before.
