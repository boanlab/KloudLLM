# Contributing

## Repository layout

| Path | Contents |
|---|---|
| `docker-compose.yml` | Gateway, LiteLLM, database, metrics-shim, portal |
| `docker-compose.gpu-exporter.yml` | Hardware metrics on a GPU node |
| `kloudllm/` | Catalogue, `nodes.yaml`, placement, fit, apply |
| `nodes.example.yaml` | Template for the untracked `nodes.yaml` |
| `docs/` | Operator documentation |
| `scripts/` | Setup, node preparation, config generation, keys |
| `services/` | One directory per service |
| `portal/` | Users' read-only portal (FastAPI) |
| `.github/workflows/` | CI and Docker Hub publishing |

Only `scripts/` and `kloudllm/__main__.py` (`endpoints --write-env`) write
`.env`; only `scripts/gen-litellm-config.sh` writes the LiteLLM config.

## Development setup

No GPU needed.

```bash
./scripts/gen-env.sh
python3 -m pip install pyyaml pytest ruff \
  -r services/metrics-shim/requirements.txt -r portal/requirements.txt
export KLOUDLLM_NODES_FILE=nodes.example.yaml
python3 -m kloudllm check --offline
```

Without an OpenRouter key or a GPU node, `setup.sh up` starts the stack
with no models.

## Running the checks

CI runs these; run them before a pull request:

```bash
bash -n scripts/*.sh
shellcheck -S warning -e SC1091 scripts/*.sh     # or koalaman/shellcheck:stable
ruff check kloudllm services portal
pytest -q kloudllm/tests services/litellm/tests \
  services/gpu-exporter/tests services/metrics-shim/tests \
  services/gateway/tests portal/tests
docker compose -f docker-compose.yml config --quiet
docker compose -f docker-compose.gpu-exporter.yml config --quiet

export KLOUDLLM_NODES_FILE=nodes.example.yaml
for id in $(python3 -m kloudllm list | cut -f1); do
  python3 -m kloudllm render --node "$id" --offline > "/tmp/node-$id.yml"
  docker compose -f "/tmp/node-$id.yml" config --quiet
done
```

Tests point the scripts elsewhere with `KLOUDLLM_ENV_FILE`,
`KLOUDLLM_LITELLM_CONFIG_FILE` and `KLOUDLLM_LITELLM_CONFIG_EXAMPLE`.

CI also checks that the pinned LiteLLM image redacts spend logs
(`services/litellm/tests/verify_spend_log_redaction.py`), that image names
agree across compose, `build-push-images.sh` and the publish workflow, and
that relative links and anchors in `*.md` resolve.

Tests need no GPU or Docker; they use synthetic inputs and a fake `curl`.
`render --offline` reads `config.json` from the local cache or the Hub.

## Conventions

- **Comments**: the current fact as a short noun phrase. No history, work
  log or restatement of the code.
- **Measured values** are labelled as measured; model-card figures are
  estimates.
- **Prices**: declared figures in `scripts/lib.sh` are the fallback for the
  live catalogue. Check with `./scripts/gen-litellm-config.sh --check-prices`;
  update `docs/models.md` in the same commit.
- **Shell scripts**: `set -euo pipefail`, output through the
  `hdr`/`info`/`ok`/`warn`/`err` helpers, diagnostics on stderr, `--help` on
  every script.
- **Docs move with the code**: a changed flag, variable or default needs its
  doc change. Prefer concrete commands.

## Publishing images

`.github/workflows/publish-images.yml` publishes `boanlab/kloudllm-*`:
`metrics-shim`, `gpu-exporter`, `portal`. The vLLM image is built on each
node by `node.sh install` and never pushed.

| Trigger | Builds | Tags |
|---|---|---|
| Push to `main` | Images whose directory changed | `latest` |
| Tag `v*` | All | `v1.2.3`, `1.2.3`, `1.2`, `latest` |
| Manual run | All, or one | The typed tag, `latest` |

A new image needs an entry in the `select` job's `catalogue`, the manual
dropdown, `BUILD_TABLE` in `scripts/build-push-images.sh`, and a compose
`image:`; CI fails when they disagree. Its directory is `services/<name>/`
(`portal/` for the portal).

## Commits and pull requests

- Subject: one short line in Korean saying what the change does; body for
  the reasoning when not obvious. `deps:` for dependency bumps, `ci:` for
  workflow bumps.
- Say how the change was verified, and plainly when GPU-only code was not
  run on GPU hardware.

## Reporting bugs

Open an issue with the command, its output, and your OS, architecture and
GPU. Redact credentials (`.env` holds live keys). Security issues:
[SECURITY.md](SECURITY.md).
