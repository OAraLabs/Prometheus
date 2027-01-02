- Kimi: the default model is `kimi-k3.2-flash` ($0.30 / $1.20 per million tokens in and out, a 1,048,576-token
  window), for `/kimi`, setup and `model.provider: kimi`. The old default, `kimi-k2.6`, is closed to Moonshot
  accounts made since 1 November 2026 and was due to retire at the end of December 2026. The model list offers
  `kimi-k3.2-flash`, `kimi-k3.1-pro`, `kimi-k3.1-pro-highspeed` and `kimi-k3`; the retiring K2 models are no longer
  offered. Prices, windows and output limits are Moonshot's, read 2027-01-01.
- Kimi: a K3 model is never sent a temperature, another sampling field it fixes, or a request to stop thinking, on
  any route, side calls included. K3 refuses them.
- Kimi: a config that still names `kimi-k2.6` works while Moonshot serves it to that account. When Moonshot refuses
  it, the chat says the model is no longer available and how to switch to `kimi-k3.2-flash`, instead of
  "Client error '404 Not Found'". `/kimi` says so as soon as it is chosen, and the daemon's log says so at start.
