- Added Hugging Face Inference Providers as an opt-in cloud provider (`provider: huggingface`,
  token in `HF_TOKEN`), available in setup as `oara setup --provider huggingface`. `HF_TOKEN` reaches a
  background worker only when the config uses Hugging Face or names `HF_TOKEN`, since the same token is often
  kept just to download models.
