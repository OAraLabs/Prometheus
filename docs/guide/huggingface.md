# Hugging Face Inference Providers

OAra Prometheus can use [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) as its model, through Hugging Face's OpenAI-compatible router at `https://router.huggingface.co/v1`. This gives one Hugging Face token access to many models, with streaming responses and tool calls.

This is an opt-in cloud provider. OAra Prometheus uses local inference by default, and choosing Hugging Face sends your prompts and tool results to Hugging Face and the provider that serves the model.

## Set up

Create a [Hugging Face access token](https://huggingface.co/settings/tokens). If you use a fine-grained token, give it the **Inference Providers** permission. Check [Hugging Face's pricing](https://huggingface.co/docs/inference-providers/pricing) for credits and billing.
Then export the token and run setup:

```bash
export HF_TOKEN="your-token"
oara setup --provider huggingface
```

To choose a model:

```bash
oara setup --provider huggingface --model "zai-org/GLM-5.3-Flash:cheapest"
```

Setup copies the token from your environment into `~/.config/prometheus/env`, which the daemon reads, and writes the configuration. It writes a new configuration file, so use it for a new install or back up an existing configuration first. For an existing install, you can also switch with `PUT /api/model` (see [Models & providers](providers.md#cloud-providers)).

Try a single request, or start the daemon:

```bash
oara --once "Say hello"
oara daemon
```

## Configure manually

Add this line to `~/.config/prometheus/env`, not to the YAML file:

```bash
HF_TOKEN=your-token
```

In `~/.prometheus/prometheus.yaml` (the default location for a packaged install; a source checkout can use `config/prometheus.yaml`), replace the `model` provider settings:

```yaml
model:
  provider: huggingface
  model: zai-org/GLM-5.3-Flash
  api_key_env: HF_TOKEN
```

Remove any `base_url` left over from a previous provider, because an explicit `base_url` takes precedence over the provider's default. Set `vision: true` under `model` only if the chosen model supports images. Restart the daemon after editing.

Another environment variable can hold the token: change `api_key_env`. OAra Prometheus does not read the token saved by `hf auth login`; put it in `HF_TOKEN` or set `api_key_env`.

## Choose a model

The default is `zai-org/GLM-5.3-Flash`. See the [Inference Providers chat documentation](https://huggingface.co/docs/inference-providers/tasks/chat-completion) or list the current router catalog:

```bash
curl -s https://router.huggingface.co/v1/models
```

Choose a model that supports tools (`supports_tools` in the catalog) so OAra Prometheus can use its tools. You can append a [routing suffix](https://huggingface.co/docs/inference-providers/routing):

| Model | Meaning |
| --- | --- |
| `zai-org/GLM-5.3-Flash` | Hugging Face's default routing |
| `zai-org/GLM-5.3-Flash:fastest` | Highest throughput |
| `zai-org/GLM-5.3-Flash:cheapest` | Lowest price |
| `zai-org/GLM-5.3-Flash:<provider>` | One specific provider |

For a proxy or custom endpoint, set `HUGGINGFACE_BASE_URL` in the env file or `model.base_url` in the YAML.

## Notes

- The setup context budget is 64,000 tokens. Change `context.effective_limit` to adjust it.
- Prices vary by the provider Hugging Face routes to. OAra Prometheus does not record a fixed price for these models and reports their cost as unknown rather than free; check your Hugging Face usage for actual charges.
- Because `HF_TOKEN` is also used to download models, its presence does not make noninteractive setup select Hugging Face automatically. Name it with `--provider huggingface`.
- The shipped [OpenShell](openshell.md) policy allows `router.huggingface.co` on port 443.

## Troubleshooting

- **401 or 403:** check that `HF_TOKEN` is valid and has permission to use Inference Providers. `oara doctor` shows whether the token is present without printing it.
- **402:** the Hugging Face account needs more Inference Providers credits.
- **Model not found:** check the current catalog and choose another model.
- **Requests go to the wrong server:** check `model.base_url` and `HUGGINGFACE_BASE_URL`.
