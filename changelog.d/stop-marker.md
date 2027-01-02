- Local models: after you press Stop, the model is told so. Your next message reaches it with one line on top,
  "[The person stopped this task here.]", right after the last row the stopped turn left, so a question sent
  afterwards is not read as a reason to carry on the stopped task. "continue" still resumes. Only the request
  carries the line, never the stored chat, and no extra message is added, so chat templates that need user and
  assistant turns to alternate still work. Cloud models are sent exactly what they were sent before.
