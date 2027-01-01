# Operator documentation

## Starting out

Deploying from scratch: the [README](../README.md#deploy-from-scratch).
Problems: [troubleshooting](troubleshooting.md).

## Structure

One gateway port, private network only. Behind it: LiteLLM on `/v1/*`
(clients) and `/litellm/*` (admin), metrics-shim on `/metrics/*`, the portal
on `/portal`. Model servers run on the GPU nodes, one container per instance
from `nodes.yaml`. Local models are `local/<id>`; an OpenRouter twin is a
separate model, and falling back to it is the client's choice
([API](api.md#saturation-429-local_saturated)).

```
clients ──key──▶ gateway :8080  (the only published port)
                  │
                  ├─ /v1/*       → LiteLLM ─┬─▶ local/<id>  GPU nodes
                  │                         └─▶ <provider>/<id>  OpenRouter
                  ├─ /litellm/*  → LiteLLM admin API and UI
                  ├─ /metrics/*  → metrics-shim → vLLM, gpu-exporter
                  └─ /portal     → portal (models, state, guides)

GPU node (nodes.yaml): kloudllm-<model> per instance + gpu-exporter
```

| Environment | Models |
|---|---|
| Linux amd64, no GPU | OpenRouter only |
| Linux amd64, RTX 5090 / PRO 5000 / PRO 6000 | Local and OpenRouter |
| Linux arm64, GB10 | Local and OpenRouter |
| Other GPUs, ROCm, macOS, Windows | OpenRouter only |

## Commands

```bash
./scripts/setup.sh up                      # (re)start the stack
./scripts/setup.sh upgrade                 # after git pull: nodes and stack
./scripts/setup.sh deploy|undeploy <model>...
./scripts/setup.sh models                  # where each model runs
./scripts/setup.sh nodes add|remove|status|check|apply|prune
./scripts/setup.sh config                  # regenerate the LiteLLM config
./scripts/setup.sh urls                    # addresses for clients
./scripts/setup.sh stop|start              # stop / resume, data kept
./scripts/setup.sh clean                   # destructive: containers, data
./scripts/manage.sh app create|rotate|delete --name <app>
./scripts/manage.sh team|user|key ...      # teams, users, keys (--help)
./scripts/manage.sh user usage             # spend vs budgets
```

`manage.sh` uses the master key through the gateway (`LITELLM_URL` to
override). After a hand edit of `nodes.yaml`: `nodes apply`
([models](models.md#nodesyaml)). Source layout:
[CONTRIBUTING](../CONTRIBUTING.md#repository-layout).

## Documents

| Document | Covers |
|---|---|
| [Prerequisites](prerequisites.md) | Hardware, adding a node, firewall |
| [Environment variables](env-reference.md) | Every `.env` key |
| [Models and nodes](models.md) | Catalogue, `nodes.yaml`, LiteLLM registration, OpenRouter |
| [GPU memory](gpu-memory.md) | Dry-run, live check, what fits per card |
| [API](api.md) | Endpoints, model names, keys, errors, metrics |
| [Portal](portal.md) | Users' pages and coding-agent guides |
| [Operations](operations.md) | Upgrade, backup, key rotation, model changes |
| [Troubleshooting](troubleshooting.md) | Symptoms, fixes, logs |

## Where to change what

| Goal | Look at |
|---|---|
| Add a GPU node | `setup.sh nodes add` ([how](prerequisites.md#adding-a-node)) |
| Which models run where | `setup.sh deploy` ([models](models.md#deploying)) |
| Add a model to the catalogue | [models](models.md#adding-a-model), `kloudllm/models.yaml` |
| Add a commercial OpenRouter model | [models](models.md#openrouter), `scripts/lib.sh` |
| vLLM memory or context | `gpu_util`, `max_len`; [GPU memory](gpu-memory.md) |
| Give an application access | `./scripts/manage.sh app create` ([API](api.md#keys)) |
| Tune the saturation gate | [`CONCURRENCY_GATE_*`](env-reference.md#5-litellm) |
| Upgrade, back up, rotate a key | [operations](operations.md) |
| Something will not start | [troubleshooting](troubleshooting.md) |
