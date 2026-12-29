- Home machines: a llama.cpp or Ollama address works with or without a trailing `/v1`. Copying the OpenAI-style address
  (`http://gpu-box:8080/v1`) used to pass the check and then show the machine as down. Both forms now name the same
  machine in the check, when it is saved, in chats and as the main model, and machines already saved with `/v1` work
  without editing. vLLM, LM Studio, TensorFold and other OpenAI-compatible servers keep their `/v1`.
