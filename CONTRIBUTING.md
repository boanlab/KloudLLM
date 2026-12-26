# Contributing

How the repository is laid out, how to run what you changed, and the
conventions the codebase holds itself to.

## Repository layout

| Path | Contents |
|---|---|
| `docker-compose.yml` | Gateway, LiteLLM, database, metrics-shim, portal |
| `docker-compose.gpu-exporter.yml` | Hardware metrics on a GPU node |
| `kloudllm/` | Catalogue, `nodes.yaml`, dry-run, rendering, apply |
| `nodes.example.yaml` | Template for the untracked `nodes.yaml` |
| `docs/` | Operator documentation |
| `scripts/` | Setup, node preparation, config generation, key management |
| `services/` | One directory per service: Dockerfile, source, config |
| `portal/` | The users' read-only portal (FastAPI) |
| `.github/workflows/` | CI and Docker Hub publishing |

Nothing outside `scripts/` and `kloudllm/__main__.py` (`endpoints --write-env`)
writes to `.env`, and nothing outside `scripts/gen-litellm-config.sh` writes
the generated LiteLLM config.

## Development setup

No GPU is needed for most of this repository.

```bash
./scripts/gen-env.sh                  # .env with generated secrets
python3 -m pip install pyyaml pytest ruff \
  -r services/metrics-shim/requirements.txt -r portal/requirements.txt
export KLOUDLLM_NODES_FILE=nodes.example.yaml
python3 -m kloudllm check --offline
```

Without an `OPENROUTER_API_KEY` or a GPU node, `setup.sh` stops early by
design (`step_env_validate`).

## Running the checks

CI runs exactly these. Run them before opening a pull request:

```bash
bash -n scripts/*.sh
shellcheck -S warning -e SC1091 scripts/*.sh     # see .shellcheckrc
ruff check kloudllm services portal              # see pyproject.toml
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

Without a local shellcheck:

```bash
docker run --rm -v "$PWD:/mnt" -w /mnt koalaman/shellcheck:stable \
  -S warning -e SC1091 scripts/*.sh
```

CI additionally verifies the pinned LiteLLM image redacts spend logs
(`services/litellm/tests/verify_spend_log_redaction.py`), checks that the
image list agrees across the compose files, `build-push-images.sh` and the
publish workflow, and checks every relative link and anchor in `*.md`.

The tests need no GPU and no Docker: they exercise the memory arithmetic, the
`nodes.yaml` validation and rendering, the LiteLLM config generation, the
concurrency gate, the gateway routes, the portal and `manage.sh` against
synthetic inputs and a fake `curl`.
`render --offline` reads each model's `config.json` from the local cache or the
Hub.

## Conventions

**Comments state the current fact, briefly.** A comment says what a value is
for or what breaks without it, in a phrase rather than a paragraph. No history,
no rejected alternatives, no work log: the repository describes its present
state, and `git log` holds the rest.

**Measured values say so.** Weights, KV sizes and throughput numbers in the
docs are measurements from a real cluster and are labelled as such. A number
copied from a model card is an estimate; mark it.

**Prices are load-bearing.** The declared figures in `scripts/lib.sh` are the
fallback for `gen-litellm-config.sh`, which reads the live OpenRouter catalogue
on every run. Check drift with `./scripts/gen-litellm-config.sh --check-prices`
and update `docs/models.md` in the same commit.

**Shell scripts are the operator interface.** They run under
`set -euo pipefail`, print progress through the `hdr`/`info`/`ok`/`warn`/`err`
helpers in `scripts/lib.sh`, and send diagnostics to stderr so that command
substitution stays clean. Every script prints its usage with `--help`.

**Documentation is part of the change.** A flag, environment variable or
default that moves without its documentation moving is an incomplete change.
`docs/` is written for an operator looking at a broken deployment: prefer the
concrete command over the general principle.

## Publishing images

`.github/workflows/publish-images.yml` owns the `boanlab/kloudllm-*` images:
`metrics-shim`, `gpu-exporter` and `portal`. The vLLM image (`services/vllm`)
is built on each GPU node by `node.sh install` and never pushed.

| Trigger | Builds | Tags |
|---|---|---|
| Push to `main` | Images whose directory changed | `latest` |
| Tag `v*` | All of them | `v1.2.3`, `1.2.3`, `1.2`, `latest` |
| Manual run | All, or one chosen image | The typed tag, `latest` |

A change elsewhere publishes nothing. Adding an image means one
entry in the `catalogue` in the `select` job, one in the manual dropdown, one
in `BUILD_TABLE` in `scripts/build-push-images.sh`, and the compose `image:`;
CI fails when the four disagree. An image's directory is
`services/<name>/`, or `portal/` for the portal.

## Commit and pull request style

One short subject, in Korean, saying what the change does, then a body
explaining the reasoning when it is not obvious. Dependency
bumps use the `deps:` prefix and workflow bumps `ci:`.

Pull requests say how the change was verified. For anything that only runs on
GPU hardware, say plainly when it was not verified there.

## Reporting bugs

Open an issue with the command you ran, the output you got, and your OS,
architecture and GPU. Redact credentials: `.env` contains live LiteLLM and
OpenRouter keys.

For security issues, follow [SECURITY.md](SECURITY.md) instead of opening a
public issue.
