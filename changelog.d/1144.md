- Pictures: Claude as the main model reads photos sent on Telegram and Discord. Before, the request failed before it was
  sent, and the photo was never looked at.
- Pictures: Ollama is asked to describe a picture with the chat's model named. Before, the request named no model, and
  Ollama refuses that.
- Pictures: a chat in Beacon that holds a photo goes on when its model can't see it: the chat moved to a text-only
  model, the model's server was restarted without vision, or `vision: true` was wrong. The model is told that it has
  not seen the picture; a model that sees gets it again. Before, every later message in that chat failed. A new photo
  that such a server refuses gets the same line in the chat as any other unseen picture, not a general error.
