- Pictures: when the model can't read a picture, Prometheus says so in the chat and tells the model that it has not seen
  it and must not guess. Before, the model got only a file name (`[The user sent an image: photo.png]`) and could make
  up what the photo showed, and the person was told nothing. This covers Beacon, the phone, Telegram and Discord.
- Pictures: a model known not to take pictures is no longer sent one: a llama.cpp or TensorFold server that says so, or
  `vision: false` on the model in `prometheus.yaml` (vLLM and other OpenAI-compatible servers). A model that nobody
  has said anything about is still tried.
- Slack: a message with a picture is answered, with a line that Prometheus doesn't read pictures sent in Slack. Before,
  the whole message was dropped, its text too, and an @mention was answered with no word of the picture.
- API: `POST /api/chat` accepts a list of text and picture parts. It reads no picture; the reply says so in `notices`.
  Before, a list was a server error.
