# Operator documentation

## Starting out

1. [Prerequisites](prerequisites.md): hardware and software checklist
2. [Environment variables](env-reference.md): filling in `.env`
3. Describe the GPU nodes in `nodes.yaml` ([models and nodes](models.md#nodesyaml))
   and check them: `./scripts/setup.sh nodes check`
4. Bring it up with `./scripts/setup.sh all`
5. Give each application its key: `./scripts/manage.sh app create --name <app>`
6. If something is wrong, go to [Troubleshooting](troubleshooting.md)

## Structure

One gateway port is exposed. Behind it, LiteLLM serves `/v1/*` (clients) and
`/litellm/*` (admin), metrics-shim serves the GPU nodes' metrics on
`/metrics/*`, and the portal serves users the model list, live state and
setup guides on `/portal`. The model servers run on the GPU nodes, one container per
instance, rendered from `nodes.yaml`; LiteLLM calls them directly with
`NODE_API_KEY`. Each local model is `local/<id>`; its OpenRouter twin, when it
has one, is a separate model under the OpenRouter slug. Falling back from one
to the other is the client's choice ([API](api.md#saturation-429-local_saturated)).

The gateway port must only be open inside a private network.

## Documents

**Setup and when something breaks**

- [Prerequisites](prerequisites.md): hardware, SSH to the nodes
- [Troubleshooting](troubleshooting.md): first checks, restart loops, vLLM cold-start failures, where the logs are
- [Environment variables](env-reference.md): every `.env` key and the generated secrets

**Models and nodes**

- [Models and nodes](models.md): the catalogue, `nodes.yaml`, what LiteLLM registers, OpenRouter
- [GPU memory](gpu-memory.md): the dry-run, the live check, what fits on each card

**Clients**

- [API](api.md): endpoints, model names, `model_info`, keys, saturation, metrics
- [Portal](portal.md): the users' pages: models, state, API and coding-agent guides

## Where to change what

| Goal | Look at |
|---|---|
| Change which models run on which node | `nodes.yaml`, then `./scripts/setup.sh nodes apply` |
| Add a model to the catalogue | [models](models.md#adding-a-model), `kloudllm/models.yaml` |
| Add a commercial OpenRouter model | [models](models.md#openrouter), `scripts/lib.sh` |
| Adjust vLLM memory or context | `gpu_util`, `max_len` in `nodes.yaml`; [GPU memory](gpu-memory.md) |
| Give an application access | `./scripts/manage.sh app create` ([API](api.md#keys)) |
| Tune the saturation gate | `CONCURRENCY_GATE_*` in [env-reference](env-reference.md#5-litellm) |
| Diagnose something that will not start | [troubleshooting](troubleshooting.md) |
