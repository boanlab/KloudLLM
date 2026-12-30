# KloudLLM

[![CI](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Self-hosted models behind one OpenAI-compatible API. GPU nodes run vLLM
(chat, embedding, rerank, transcription) and vllm-omni (image, speech);
LiteLLM registers them next to the OpenRouter catalogue; one gateway port
serves it all. Each application gets its own LiteLLM key;
[`KloudChat`](https://github.com/boanlab/KloudChat) is one such client.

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

**Keep the gateway port inside a private network.** `/v1/*` and `/litellm/*`
need a LiteLLM key, `/metrics/*` the `METRICS_KEY`; the portal is open but
shows no key. See [docs/api.md](docs/api.md) and [SECURITY.md](SECURITY.md).

## Quick start

```bash
./scripts/gen-env.sh                  # .env with generated secrets
$EDITOR .env                          # OPENROUTER_API_KEY, HF_TOKEN
cp nodes.example.yaml nodes.yaml      # GPU nodes and their models
$EDITOR nodes.yaml
./scripts/setup.sh nodes check        # fit check, changes nothing
./scripts/setup.sh all                # nodes, then the stack
./scripts/manage.sh app create --name kloudchat   # an app key
./scripts/setup.sh urls               # addresses for clients
```

- An OpenRouter key or a GPU node is required.
- Images come from Docker Hub; `setup.sh all --build` builds the working tree.
- Settings: [docs/env-reference.md](docs/env-reference.md). `nodes.yaml`:
  [docs/models.md](docs/models.md#nodesyaml).

## GPU nodes

`nodes.yaml` (untracked) says what runs where. The orchestrator pushes the
repository to each node over SSH, runs `scripts/node.sh` there, and starts
the rendered `compose.node.yml`.

```bash
./scripts/setup.sh nodes install          # images and gpu-exporter
./scripts/setup.sh nodes download         # weights
./scripts/setup.sh nodes check            # dry-run on free memory
./scripts/setup.sh nodes check --offline  # dry-run on declared specs
./scripts/setup.sh nodes check --live     # start, measure, remove
./scripts/setup.sh nodes apply            # converge, re-register
./scripts/setup.sh nodes status           # containers, health, cards
```

- `--node <id|host>` limits any command to one node.
- Only [`kloudllm/models.yaml`](kloudllm/models.yaml) models can be placed;
  extra flags go in the instance's `args`.
- Model servers require `NODE_API_KEY` on `/v1`; keep node ports reachable
  from the orchestrator only ([firewall](docs/prerequisites.md#firewall)).

## Operations

```bash
./scripts/setup.sh up             # (re)start the stack, no node work
./scripts/setup.sh config         # regenerate the LiteLLM config
./scripts/setup.sh stop|start     # stop / resume, data kept
./scripts/setup.sh clean          # destructive: containers and data

./scripts/manage.sh app create --name <app>   # team and key
./scripts/manage.sh app rotate --name <app>   # new key, old revoked
./scripts/manage.sh user usage                # spend vs budgets
```

`manage.sh` uses the master key through the gateway (`LITELLM_URL` to
override). Every script has `--help`.

## Layout

```
docker-compose.yml               gateway, LiteLLM + DB, metrics-shim, portal
docker-compose.gpu-exporter.yml  hardware metrics on a GPU node
nodes.example.yaml               template for nodes.yaml
kloudllm/                        catalogue, dry-run, render, apply (python -m)
.env.example, .env.node.example  orchestrator and GPU node settings
scripts/                         setup, node, keys, config generation
services/                        one directory per service, incl. vllm
portal/                          users' portal (FastAPI, read-only)
docs/                            operator documentation
```

## Supported environments

| Environment | Models |
|---|---|
| Linux amd64, no GPU | OpenRouter only |
| Linux amd64, RTX 5090 / RTX PRO 5000 / 6000 Blackwell | Local and OpenRouter |
| Linux arm64, GB10 | Local and OpenRouter |
| Other GPUs, ROCm, macOS, Windows | OpenRouter only |

Local catalogue: `qwen3.8-27b`, `qwen3.8-flash` (chat), `bge-m3`
(embedding), `bge-reranker-v2-m3` (rerank), `whisper-large-v3`
(transcription), `z-image-turbo`, `qwen-image-2512`, `qwen-image-edit-2511`
(image), `qwen3-tts` (speech). See [docs/models.md](docs/models.md).

## Documentation

- [`docs/`](docs/): prerequisites, settings, models, GPU memory, API,
  troubleshooting
- [`CONTRIBUTING.md`](CONTRIBUTING.md): checks and conventions
- [`SECURITY.md`](SECURITY.md): threat model, reporting

## License

Apache-2.0, see [LICENSE](LICENSE).
