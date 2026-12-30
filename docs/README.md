# Operator documentation

## Starting out

1. [Prerequisites](prerequisites.md): hardware, software, SSH
2. [Environment variables](env-reference.md): filling in `.env`
3. Describe the GPU nodes in `nodes.yaml` ([models and nodes](models.md#nodesyaml))
   and check them: `./scripts/setup.sh nodes check`
4. Bring it up: `./scripts/setup.sh all`
5. A key per application: `./scripts/manage.sh app create --name <app>`
6. Problems: [Troubleshooting](troubleshooting.md)

## Structure

One gateway port, private network only. Behind it: LiteLLM on `/v1/*`
(clients) and `/litellm/*` (admin), metrics-shim on `/metrics/*`, the portal
on `/portal`. Model servers run on the GPU nodes, one container per instance
from `nodes.yaml`. Local models are `local/<id>`; an OpenRouter twin is a
separate model, and falling back to it is the client's choice
([API](api.md#saturation-429-local_saturated)).

## Documents

| Document | Covers |
|---|---|
| [Prerequisites](prerequisites.md) | Hardware, SSH, firewall |
| [Environment variables](env-reference.md) | Every `.env` key |
| [Models and nodes](models.md) | Catalogue, `nodes.yaml`, LiteLLM registration, OpenRouter |
| [GPU memory](gpu-memory.md) | Dry-run, live check, what fits per card |
| [API](api.md) | Endpoints, model names, keys, errors, metrics |
| [Portal](portal.md) | Users' pages and coding-agent guides |
| [Troubleshooting](troubleshooting.md) | Symptoms, fixes, logs |

## Where to change what

| Goal | Look at |
|---|---|
| Which models run where | `nodes.yaml`, then `./scripts/setup.sh nodes apply` |
| Add a model to the catalogue | [models](models.md#adding-a-model), `kloudllm/models.yaml` |
| Add a commercial OpenRouter model | [models](models.md#openrouter), `scripts/lib.sh` |
| vLLM memory or context | `gpu_util`, `max_len`; [GPU memory](gpu-memory.md) |
| Give an application access | `./scripts/manage.sh app create` ([API](api.md#keys)) |
| Tune the saturation gate | [`CONCURRENCY_GATE_*`](env-reference.md#5-litellm) |
| Something will not start | [troubleshooting](troubleshooting.md) |
