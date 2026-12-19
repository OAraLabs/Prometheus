- Added owner-only media generation proxy routes (`GET /api/media/providers` and
  `POST /api/media/generate`) so local companion extensions can generate images
  and videos through Prometheus's configured provider credentials (preferring
  SuperGrok xAI OAuth over `XAI_API_KEY`, plus `GEMINI_API_KEY`) without ever
  handling raw credentials.
  Media downloads send the Gemini key only to `generativelanguage.googleapis.com`
  and drop it on any cross-origin redirect, and each download hop connects to the
  address that passed the public-IP check.
