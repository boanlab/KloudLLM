# KloudLLM

[![CI](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Self-hosted models behind one OpenAI-compatible API. KloudLLM runs models on
GPU nodes with vLLM (chat, embedding, rerank, transcription) and vllm-omni
(image, speech), registers every one of them in LiteLLM next to the OpenRouter
catalogue, and exposes the result through **one gateway port**.

Any OpenAI-compatible client is a user of it; each application gets its own
LiteLLM key. [`KloudChat`](https://github.com/boanlab/KloudChat) is one such
client. Chat tools (search, fetch, code execution, research) belong to KloudChat.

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

**The gateway port must only be open inside a private network.** `/v1/*` and
`/litellm/*` are authenticated by LiteLLM keys, `/metrics/*` by `METRICS_KEY`;
the portal is open to anyone who reaches the port and shows what the network
already serves (models, their state, GPU usage), never a key.
Details: [docs/api.md](docs/api.md), [docs/portal.md](docs/portal.md), [SECURITY.md](SECURITY.md).

## Quick start

```bash
./scripts/gen-env.sh                  # .env with generated secrets
$EDITOR .env                          # OPENROUTER_API_KEY, HF_TOKEN
cp nodes.example.yaml nodes.yaml      # GPU nodes and their models
$EDITOR nodes.yaml
./scripts/setup.sh nodes check        # fit check, changes nothing
./scripts/setup.sh all                # nodes, then the stack
./scripts/manage.sh app create --name kloudchat   # an app key
```

Images come from Docker Hub; `./scripts/setup.sh all --build` builds this
working tree's images instead. `./scripts/setup.sh urls` prints the addresses.

### What to fill in

| Setting | Where | For |
|---|---|---|
| `OPENROUTER_API_KEY` | `.env` | Commercial models and OpenRouter twins |
| `HF_TOKEN` (optional) | `.env` | Gated Hugging Face repositories |
| `host`, `models` | `nodes.yaml` | Each node's SSH target and catalogue ids |
| `VLLM_ENDPOINTS` (optional) | `.env` | Servers run outside `nodes.yaml` |
| `IMAGE_ENDPOINTS` (optional) | `.env` | Image servers run outside `nodes.yaml` |

`nodes.yaml` is described in [docs/models.md](docs/models.md#nodesyaml), with
[nodes.example.yaml](nodes.example.yaml) as the template.

`NODE_ENDPOINTS`, `NODE_IMAGE_ENDPOINTS` and `NODE_HOSTS` in `.env` are written
from `nodes.yaml`; do not edit them. `.env` belongs to the orchestrator; a GPU
node reads its own `.env`, seeded from [`.env.node.example`](.env.node.example).
At least one of an OpenRouter key or a GPU node is required.

## GPU nodes

`nodes.yaml` (untracked) is the single description of what runs where. The
orchestrator works over SSH: it pushes the repository to each node, runs
`scripts/node.sh` there, renders each node's `compose.node.yml` and starts it.

```bash
./scripts/setup.sh nodes install          # images and gpu-exporter
./scripts/setup.sh nodes download         # weights for each node
./scripts/setup.sh nodes check            # dry-run on free memory
./scripts/setup.sh nodes check --offline  # dry-run on declared specs
./scripts/setup.sh nodes check --live     # start, measure, remove
./scripts/setup.sh nodes apply            # converge, re-register
./scripts/setup.sh nodes status           # containers, health, cards
```

`--node <id|host>` narrows any of them to one node. Only models in
[`kloudllm/models.yaml`](kloudllm/models.yaml) can be placed; flags beyond the
catalogue's go in the instance's `args` in `nodes.yaml`. The dry-run and the
live check are in [docs/gpu-memory.md](docs/gpu-memory.md).

Every model server requires `NODE_API_KEY` on `/v1` (vLLM's `--api-key`);
`/health` and `/metrics` stay open for the health check and the metrics shim.
Keep the node ports reachable from the orchestrator only.

## Layout

```
docker-compose.yml               gateway, LiteLLM + DB, metrics-shim, portal
docker-compose.gpu-exporter.yml  hardware metrics on a GPU node
nodes.example.yaml               template for nodes.yaml
kloudllm/                        catalogue, dry-run, render, apply (python -m)
kloudllm/models.yaml             every model a node can run
.env.example                     orchestrator settings
.env.node.example                GPU node settings
scripts/                         setup, node, keys, config generation
services/                        one directory per service, incl. vllm
portal/                          users' portal (FastAPI, read-only)
docs/                            operator documentation
```

## Operations

```bash
./scripts/setup.sh up             # (re)start the stack, no node work
./scripts/setup.sh config         # regenerate LiteLLM config
./scripts/setup.sh stop|start     # stop / resume, data kept
./scripts/setup.sh clean          # destructive: containers and data

./scripts/manage.sh app create --name <app>   # team and key
./scripts/manage.sh app rotate --name <app>   # new key, old revoked
./scripts/manage.sh user usage                # spend vs budgets
```

`manage.sh` reaches LiteLLM through the gateway
(`http://localhost:<GATEWAY_PORT>/litellm`; override with `LITELLM_URL`) with
the master key, which stays with the operator. Every script prints its usage
with `--help`.

## Supported environments

| Environment | Models |
|---|---|
| Linux amd64, no GPU | OpenRouter only |
| Linux amd64, RTX 5090 | Local and OpenRouter |
| Linux amd64, RTX PRO 5000 / 6000 Blackwell | Local and OpenRouter |
| Linux arm64, GB10 | Local and OpenRouter |
| Other GPUs, ROCm, macOS, Windows | OpenRouter only |

The catalogue holds `qwen3.8-27b` and `qwen3.8-flash` (chat), `bge-m3`
(embedding), `bge-reranker-v2-m3` (rerank), `whisper-large-v3`
(transcription), `z-image-turbo`, `qwen-image-2512` and `qwen-image-edit-2511`
(image) and `qwen3-tts` (speech); see [docs/models.md](docs/models.md).

## Documentation

- [`docs/`](docs/): prerequisites, settings, models, GPU memory, API,
  troubleshooting
- [`CONTRIBUTING.md`](CONTRIBUTING.md): layout, checks, conventions
- [`SECURITY.md`](SECURITY.md): threat model and how to report a vulnerability

## License

Apache-2.0, see [LICENSE](LICENSE).
