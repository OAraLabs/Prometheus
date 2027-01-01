- Setup: checking a Gemini key now also sends one one-token chat, after the free model list, through the address
  Prometheus sends Gemini chats to and with the default model. The key is only `ok` if that chat answers. A 429 there
  means the key is good but Google will not run a chat for it right now (a rate limit or a quota), so the check says
  so instead of calling the key bad, and saving it says the same. A key the model list refuses still spends nothing.
