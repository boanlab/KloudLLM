# KloudLLM

[![CI](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml/badge.svg)](https://github.com/boanlab/KloudLLM/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

Self-hosted models and OpenRouter behind one OpenAI-compatible API, one key
per application. Keep it inside a private network ([SECURITY.md](SECURITY.md)).

## Requirements

| Machine | Needs |
|---|---|
| Orchestrator | Linux, Docker with Compose v2, `git` |
| GPU node (optional) | Debian/Ubuntu, NVIDIA driver R580+, a sudo user |

Without a GPU node, set `OPENROUTER_API_KEY` in `.env` and skip steps 3–4.
Details: [docs/prerequisites.md](docs/prerequisites.md).

## Deploy from scratch

**1. Get the code**

```bash
git clone https://github.com/boanlab/KloudLLM.git && cd KloudLLM
```

**2. Start the stack**

```bash
./scripts/setup.sh up
```

The first run creates `.env` with generated secrets. For OpenRouter, set
`OPENROUTER_API_KEY` in `.env` and run `up` again.

**3. Add a GPU node** (once per node)

```bash
ssh-copy-id ops@10.0.0.11
./scripts/setup.sh nodes add ops@10.0.0.11
```

Installs Docker and the NVIDIA runtime on the node, pulls the images and sets
the firewall.

**4. Deploy models**

```bash
./scripts/setup.sh deploy qwen3.8-27b bge-m3
```

Places each model where it fits, starts it and registers it.
`./scripts/setup.sh models` lists the models and where they run.

**5. Create a key for an application**

```bash
./scripts/manage.sh app create --name myapp   # prints KEY
./scripts/setup.sh urls                       # base URL for clients
```

**6. Call it**

```bash
curl -s http://<host>:8080/v1/chat/completions \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"local/qwen3.8-27b","messages":[{"role":"user","content":"hi"}]}'
```

## Next

- Stop a model or drop a node: `setup.sh undeploy <model>`,
  `setup.sh nodes remove <node>`
- All commands: `./scripts/setup.sh --help`, `./scripts/manage.sh --help`
- Models, API, troubleshooting: [docs/](docs/README.md)
- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md)

## License

Apache-2.0, see [LICENSE](LICENSE).
