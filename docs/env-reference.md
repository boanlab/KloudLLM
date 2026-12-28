# Environment variables

`./scripts/gen-env.sh` creates `.env` (mode 600) from `.env.example` and
replaces every `change-me-*` value with a generated secret; what is left to
fill in is external keys. Secret values are not printed.

```bash
# create (skipped if .env exists)
./scripts/gen-env.sh
# fill only empty or change-me-* secrets; the rest stays
./scripts/gen-env.sh --fill
# recreate; every secret changes, the old file kept as .env.bak.<time>
./scripts/gen-env.sh --force
```

An existing database keeps the password it was created with: after `--force`,
or a `--fill` of `LITELLM_DB_PASSWORD`, restore the old value or reset the
database. What runs on the GPU nodes is not in `.env` but in `nodes.yaml`
([models and nodes](models.md#nodesyaml)).

## 1. Filled in by a human

| Variable | Value |
|---|---|
| `OPENROUTER_API_KEY` | `sk-or-v1-...` |
| `HF_TOKEN` | token |
| `VLLM_ENDPOINTS` | `http://host:port,id=http://host:port` |
| `IMAGE_ENDPOINTS` | `id=http://host:port,...` |
| `OR_*` | see [section 5](#5-litellm) |

- **`OPENROUTER_API_KEY`**: commercial models and the OpenRouter twins.
  Required without a GPU node.
- **`HF_TOKEN`**: gated Hugging Face repositories: `config.json` for
  `nodes check`, and seeded into a node's `.env` for its downloads.
- **`VLLM_ENDPOINTS`**: vLLM servers you run yourself, outside `nodes.yaml`. A
  bare URL is asked what it serves; `id=URL` is registered even while down.
- **`IMAGE_ENDPOINTS`**: vllm-omni image servers you run yourself.
- **`OR_*`**: which OpenRouter models are registered, and how they are routed.

`setup.sh` refuses to continue unless at least one of `OPENROUTER_API_KEY` or a
GPU node (`nodes.yaml`, or a server in `.env`) is present.

## 2. Written from nodes.yaml

Do not edit these: `./scripts/setup.sh nodes apply` and
`setup.sh up`/`all`/`config` (through
`python3 -m kloudllm endpoints --write-env`) rewrite them.

| Variable | Contents |
|---|---|
| `NODE_ENDPOINTS` | `id=http://address:port` per non-image instance |
| `NODE_IMAGE_ENDPOINTS` | The same for image instances |
| `NODE_HOSTS` | Every node's address, for gpu-exporter |

The two endpoint lists leave out nodes on `hold`; `NODE_HOSTS` includes them.

## 3. Exposure and sizing

| Variable | Default | Notes |
|---|---|---|
| `GATEWAY_PORT` | `8080` | The only published port; keep it private |
| `GPU_EXPORTER_PORT` | `9835` | gpu-exporter on every GPU node |
| `PORTAL_PUBLIC_URL` | blank | Gateway address in the portal's examples |
| `PORTAL_KEY_CONTACT` | `KloudLLM 운영자` | Who users ask for a key |
| `PORTAL_TITLE` | `KloudLLM` | The portal's site name |
| `LITELLM_NUM_WORKERS` | `4` | LiteLLM workers, ~600 MB of RAM each |
| `KLOUDLLM_IMAGE_NS` | `boanlab` | Image namespace |
| `KLOUDLLM_IMAGE_TAG` | `latest` | Image tag |

- **`GATEWAY_PORT`**: keep it inside a private network.
- **`PORTAL_PUBLIC_URL`**: e.g. `http://llm.lab:8080`; blank means the address
  the browser used.
- **`PORTAL_KEY_CONTACT`**: shown on every portal page.
- **`KLOUDLLM_IMAGE_NS` / `KLOUDLLM_IMAGE_TAG`**: images are pulled and pushed
  as `<NS>/kloudllm-*:<TAG>`.

`setup.sh` pulls the images. The `Publish images` workflow builds and pushes an
image whenever its service directory changes on `main`; `setup.sh all --build`
runs the working tree's own images instead; `./scripts/build-push-images.sh`
publishes to another registry.

## 4. Generated secrets

Filled in by `gen-env.sh`. If you create them yourself, keep the formats below.

| Variable | Format | Used by |
|---|---|---|
| `LITELLM_MASTER_KEY` | `sk-` + 64 hex | LiteLLM admin (operator only) |
| `LITELLM_DB_PASSWORD` | 32 hex | LiteLLM's postgres |
| `LITELLM_DB_USER` | string | LiteLLM's postgres |
| `NODE_API_KEY` | `node-` + 48 hex | GPU-node model servers, on `/v1` |
| `METRICS_KEY` | 64 hex | The gateway, on `/metrics/*` |

- **`LITELLM_MASTER_KEY`**: used by `manage.sh` and the admin UI at
  `http://<host>:<GATEWAY_PORT>/litellm/ui/` (user `admin`). Operator only;
  applications get their own keys.
- **`LITELLM_DB_USER`**: `kloudllm-litellm` in `.env.example`; compose falls
  back to `litellm`.
- **`NODE_API_KEY`**: every GPU-node model server requires it on `/v1` (vLLM's
  `--api-key`, from `VLLM_API_KEY` in the container); LiteLLM sends it.
  `nodes apply` writes it into each node's `.env`.
- **`METRICS_KEY`**: required by the gateway on `/metrics/*` as
  `X-Metrics-Key`; 401 otherwise. Compose refuses to start the gateway without
  it, and a value under 32 characters denies all of `/metrics`. Hex only.

Rotating `NODE_API_KEY`: change it in `.env`, run
`./scripts/setup.sh nodes apply` (each node's `.env` and containers), then
`docker compose up -d litellm`.

## 5. LiteLLM

| Variable | Default |
|---|---|
| `LITELLM_LOG` | `INFO` |
| `LITELLM_URL` | `http://localhost:<GATEWAY_PORT>/litellm` |

`LITELLM_URL` is where `manage.sh` reaches LiteLLM; it is read from the shell
first, then `.env`.

### OpenRouter catalogue and routing

- **`OR_PROVIDER_ALLOW`**: OpenRouter providers `gen-litellm-config.sh`
  registers, for commercial, image, audio and free models. Default, comma
  separated: `qwen`, `deepseek`, `anthropic`, `google`, `moonshotai`,
  `nvidia`, `openai`, `perplexity`, `x-ai`, `z-ai`, `bytedance-seed`,
  `meta-llama`, `mistralai`. An empty value means this default, not "no
  limit"; `*` allows every provider. `local/` routes are unaffected. Read from
  the shell first, then `.env`.
- **`OR_MODEL_EXCLUDE`** (default empty): comma-separated OpenRouter models to
  remove from what is allowed: a `provider/` prefix, a `provider/model` id, or
  a glob. Free models keep their `:free` suffix, and `provider/model` also
  matches `provider/model:free`. The generator logs one line naming everything
  left out; `manage.sh team sync` then drops them from team model lists.
- **`OR_OPEN_WEIGHT_POLICY`** (default `off`): `strict` means an open-weight
  model (see `OR_OPEN_WEIGHT`) runs only on OpenRouter endpoints that disclose
  their quantization and are ZDR; a model with none is left out. See
  [Run policy](models.md#run-policy).
- **`OR_OPEN_WEIGHT`**: globs of the models the strict policy treats as
  open-weight. Empty means the default, comma separated: `openai/gpt-oss-*`,
  `google/gemma-*`, `meta-llama/*`, `nvidia/nemotron-*`, `deepseek/*`,
  `z-ai/*`, `moonshotai/*`, `qwen/qwen3-coder*`, `qwen/qwen3.5-*`,
  `qwen/qwen3.6-*`, `qwen/qwen3-vl-*`, `mistralai/mistral-nemo`,
  `mistralai/ministral-*`, `mistralai/mistral-small-*`.
- **`OR_OPEN_WEIGHT_QUANTIZATIONS`** (default
  `int4,int8,fp4,fp6,fp8,fp16,bf16,fp32`): the `provider.quantizations` sent
  under the strict policy.
- **`OR_PROVIDER_PIN`** (default empty): `pattern=Provider[|Provider]`, comma
  separated, e.g. `anthropic/*=Anthropic,moonshotai/kimi-k3=Wafer`. An
  ineligible pin is ignored with a warning.
- **`OR_ZDR_ONLY`** (default `0`): `1` makes every OpenRouter request carry
  `provider.zdr: true`; a model with no ZDR endpoint is left out.

### Concurrency gate

| Variable | Default | Notes |
|---|---|---|
| `CONCURRENCY_GATE_CAPS` | each model's `max_inflight` | Overrides the caps (below) |
| `CONCURRENCY_GATE_TTL` | `1.5` | Seconds between vLLM capacity polls |
| `CONCURRENCY_GATE_SCRAPE_TIMEOUT` | `1.0` | Timeout of one vLLM metrics request |
| `CONCURRENCY_GATE_DEBUG` | (empty) | `1` logs the gate's decisions |
| `CONCURRENCY_GATE_FORCE` | (empty) | Models answered 429 as if saturated |

- **`CONCURRENCY_GATE_CAPS`**: a JSON map `{"local/<id>": <int>}`; `0` turns
  a model's gate off. Without it each model's `max_inflight` applies (256 when
  unset).
- **`CONCURRENCY_GATE_TTL`**: `Retry-After` is twice this, rounded up.
- **`CONCURRENCY_GATE_FORCE`**: comma-separated model names, for testing.

### Shell only

Read by `gen-litellm-config.sh` from the shell, not from `.env`:

| Variable | Default | Notes |
|---|---|---|
| `KLOUDLLM_OR_VARIANT` | `:floor` | Provider-routing suffix on chat routes |
| `KLOUDLLM_PRE_CALL_HEADROOM` | `4096` | Tokens held back from local contexts |
| `KLOUDLLM_ENV_FILE` | repository path | Override used by the tests |
| `KLOUDLLM_LITELLM_CONFIG_FILE` | repository path | Override used by the tests |
| `KLOUDLLM_LITELLM_CONFIG_EXAMPLE` | repository path | Override used by the tests |

- **`KLOUDLLM_OR_VARIANT`**: the OpenRouter provider-routing suffix on chat
  routes. `:nitro` for throughput, empty for the OpenRouter default.
- **`KLOUDLLM_PRE_CALL_HEADROOM`**: tokens subtracted from each local model's
  context when declaring `max_input_tokens`.

## 6. GPU node `.env`

A node reads its own `.env` next to `compose.node.yml` in its copy of the
repository. `node.sh install` creates it from `.env.node.example` when absent;
`setup.sh nodes ...` seeds one from the orchestrator's `HF_TOKEN`,
`KLOUDLLM_IMAGE_*` and `GPU_EXPORTER_PORT` plus the node's `models_root` when
the node has none. What the node serves, and with which limits, is
`nodes.yaml`, not this file.

| Variable | Default | Notes |
|---|---|---|
| `HF_TOKEN` | (empty) | Gated repositories for `node.sh download` |
| `VLLM_MODELS_ROOT` | `/var/lib/vllm/models` | Where weights go |
| `VLLM_IMAGE` | `kloudllm-vllm:local` | The vLLM image the instances run |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.36.0` | Upstream image |
| `VLLM_BASE_DIGEST` | (empty) | Its resolved digest, recorded by `install` |
| `VLLM_OMNI_IMAGE` | `vllm/vllm-omni:v0.30.0` | Image and speech models |
| `NODE_API_KEY` | (empty) | Written by the orchestrator's `apply` |
| `GPU_EXPORTER_PORT` | `9835` | |

- **`VLLM_MODELS_ROOT`**: keep it equal to the node's `models_root`.
- **`VLLM_IMAGE`**: this repo's layer (`services/vllm/Dockerfile`) over the
  upstream image, built by `node.sh install`. Another value is an override
  `install` keeps.
- **`VLLM_BASE_IMAGE` / `VLLM_BASE_DIGEST`**: the upstream image and the digest
  it resolved to. A rebuild pins to the digest;
  `node.sh install --reinstall --image <tag>` moves to another.

## 7. Shell-only variables

| Variable | Default | Effect |
|---|---|---|
| `KLOUDLLM_NODES_FILE` | `./nodes.yaml` | The nodes file |
| `KLOUDLLM_VLLM_WAIT_TIMEOUT` | 1200 s | Model-server deadline (below) |
| `KLOUDLLM_VLLM_WAIT_INTERVAL` | 10 s | Probe interval while waiting |
| `KLOUDLLM_NO_AUTOINSTALL` | | `1`: do not auto-install PyYAML via apt |
| `KLOUDLLM_LEDGER_DIR` | `data/ledger` | Where `manage.sh` keeps issued keys |
| `YES` | | `1`: skip confirmation prompts (below) |

`KLOUDLLM_VLLM_WAIT_TIMEOUT` is how long to wait for the model servers before
config generation. `YES=1` skips the confirmations of `clean` and
`nodes apply`.
