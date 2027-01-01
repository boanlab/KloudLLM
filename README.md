# KloudLLM

[![CI](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Self-hosted models and OpenRouter behind one OpenAI-compatible API, one key
per application. Keep it inside a private network ([SECURITY.md](SECURITY.md)).

## Requirements

| Machine | Needs |
|---|---|
| Orchestrator | Linux, Docker (Compose v2), Python 3.11+, git |
| GPU node (optional) | Debian/Ubuntu, NVIDIA driver R580+, passwordless sudo |

The orchestrator also uses `jq`, `curl`, `rsync` and `ssh`.
Details: [docs/prerequisites.md](docs/prerequisites.md).

Without a GPU node, use OpenRouter only (step 2) and skip steps 3–4.

## Deploy from scratch

**1. Get the code**

```bash
git clone https://github.com/boanlab/KloudLLM.git && cd KloudLLM
```

**2. Start the stack**

```bash
./scripts/setup.sh up
```

The first run creates `.env` with generated secrets.

To use OpenRouter, set `OPENROUTER_API_KEY` in `.env`, then start again:

```bash
./scripts/setup.sh up
```

**3. Add a GPU node** (once per node)

```bash
ssh-copy-id ops@10.0.0.11
./scripts/setup.sh nodes add ops@10.0.0.11
```

Installs Docker and the NVIDIA runtime on the node, pulls the images, sets
the firewall and prints the node's id (here `11`).

**4. Deploy models**

```bash
./scripts/setup.sh models                                  # deployable models
./scripts/setup.sh deploy qwen3.8-27b --node 11 --dry-run  # does it fit on node 11?
./scripts/setup.sh deploy qwen3.8-27b bge-m3               # deploy
```

`--node` takes the node's id from step 3, not its address: `nodes add` names
a node by the last octet of its IPv4 address (`ops@10.0.0.11` → `11`) or by
the first label of its hostname. `./scripts/setup.sh models` lists the ids.

- `--dry-run` shows the node, card and memory, or why it does not fit, and
  changes nothing. Without `--node`, the node with the most room is chosen.
- `deploy` downloads the weights from Hugging Face to the node, starts the
  servers and registers them. Gated models need `HF_TOKEN` in `.env`.

**5. Create a key for an application**

```bash
./scripts/manage.sh app create --name myapp   # prints KEY
./scripts/setup.sh urls                       # API and portal addresses
```

**6. Call it**

```bash
curl -s http://<host>:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"local/qwen3.8-27b","messages":[{"role":"user","content":"hi"}]}'
```

The portal, `http://<host>:8080/portal`, lists the models, their state and
setup guides for coding agents; it needs no key.

## Next

- Upgrade: `git pull && ./scripts/setup.sh upgrade`
- Stop a model: `./scripts/setup.sh undeploy <model>`
- Drop a node: `./scripts/setup.sh nodes remove <node>`
- Backup, key rotation, model changes: [operations](docs/operations.md)
- All commands: `./scripts/setup.sh --help`, `./scripts/manage.sh --help`
- Models, API, troubleshooting: [docs/](docs/README.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

## License

Apache-2.0, see [LICENSE](LICENSE).
