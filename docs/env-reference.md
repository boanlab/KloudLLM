# Environment variables

`setup.sh` creates `.env` (mode 600) on first use and fills empty or
`change-me-*` secrets on every run (`gen-env.sh`, `gen-env.sh --fill`).

- Secret values are never printed.
- The database keeps the password it was created with; to change it, see
  [rotating secrets](operations.md#rotating-secrets). `gen-env.sh --force`
  recreates every secret (old file kept as `.env.bak.<time>`).
- What runs on the GPU nodes is `nodes.yaml`, not `.env`
  ([models and nodes](models.md#nodesyaml)).

## 1. Filled in by a human

| Variable | Value | For |
|---|---|---|
| `OPENROUTER_API_KEY` | `sk-or-v1-...` | OpenRouter models and twins |
| `HF_TOKEN` | token | Gated repositories; copied to every node |
| `VLLM_ENDPOINTS` | `URL,id=URL` | vLLM servers outside `nodes.yaml` |
| `IMAGE_ENDPOINTS` | `id=URL,...` | vllm-omni image servers outside `nodes.yaml` |
| `OR_*` | [section 5](#5-litellm) | OpenRouter registration and routing |

- Without `OPENROUTER_API_KEY` or a GPU node, `setup.sh up` starts the stack
  with no models and says so.
- `VLLM_ENDPOINTS`: a bare URL is asked what it serves; `id=URL` is
  registered even while down.

## 2. Written from nodes.yaml

Do not edit. `deploy`, `undeploy`, `nodes apply`, `nodes remove`, `up`,
`upgrade` and `config` rewrite them
(`python3 -m kloudllm endpoints --write-env`).

| Variable | Contents |
|---|---|
| `NODE_ENDPOINTS` | `id=http://address:port` per non-image instance |
| `NODE_IMAGE_ENDPOINTS` | The same for image instances |
| `NODE_HOSTS` | Every node's address, `hold` nodes included |

## 3. Exposure and sizing

| Variable | Default | Notes |
|---|---|---|
| `GATEWAY_PORT` | `8080` | The only published port; private network only |
| `GPU_EXPORTER_PORT` | `9835` | gpu-exporter on every GPU node |
| `PORTAL_PUBLIC_URL` | blank | Address in the portal's examples; blank: the browser's |
| `PORTAL_KEY_CONTACT` | `KloudLLM 운영자` | Whom users ask for a key |
| `PORTAL_TITLE` | `KloudLLM` | Portal site name |
| `PORTAL_STATUS_TTL` | `5` | Seconds the portal caches model state |
| `LITELLM_DB_USER` | `kloudllm-litellm` | Postgres user (unset: `litellm`) |
| `LITELLM_NUM_WORKERS` | `4` | ~600 MB of RAM each |
| `KLOUDLLM_IMAGE_NS` | `boanlab` | Images `<NS>/kloudllm-*:<TAG>` |
| `KLOUDLLM_IMAGE_TAG` | `latest` | |

- `GATEWAY_PORT` changed on an orchestrator that is also a GPU node:
  `setup.sh nodes firewall` again (with the same `--allow`, if one was given).

`setup.sh` pulls the images; `setup.sh up --build` builds the working tree's;
`./scripts/build-push-images.sh` publishes to another registry.

## 4. Generated secrets

Filled in by `gen-env.sh`; keep these formats if you set them yourself.

| Variable | Format | Used by |
|---|---|---|
| `LITELLM_MASTER_KEY` | `sk-` + 64 hex | `manage.sh`, admin UI (user `admin`); operator only |
| `LITELLM_DB_PASSWORD` | 32 hex | LiteLLM's postgres |
| `NODE_API_KEY` | `node-` + 48 hex | Model servers' `/v1` (vLLM `--api-key`) |
| `METRICS_KEY` | 64 hex | Gateway `/metrics/*` (`X-Metrics-Key`) |

- Admin UI: `http://<host>:<GATEWAY_PORT>/litellm/ui/`.
- `METRICS_KEY`: hex only, 32+ characters, or the gateway denies all of
  `/metrics`; compose will not start the gateway without it.
- Rotating any of them: [operations](operations.md#rotating-secrets).

## 5. LiteLLM

| Variable | Default |
|---|---|
| `LITELLM_LOG` | `INFO` |
| `LITELLM_URL` | `http://localhost:<GATEWAY_PORT>/litellm` |

### OpenRouter catalogue and routing

Read from the shell first, then `.env`. See [models](models.md#openrouter).

| Variable | Default | Effect |
|---|---|---|
| `OR_PROVIDER_ALLOW` | list below | Providers; `*` all, empty = default |
| `OR_MODEL_EXCLUDE` | empty | Providers, models or globs to drop |
| `OR_OPEN_WEIGHT_POLICY` | `off` | `strict`: [run policy](models.md#run-policy) |
| `OR_OPEN_WEIGHT` | list below | Globs `strict` treats as open-weight |
| `OR_OPEN_WEIGHT_QUANTIZATIONS` | list below | Sent under `strict` |
| `OR_PROVIDER_PIN` | empty | Providers per model, example below |
| `OR_ZDR_ONLY` | `0` | `1`: ZDR on every request |

- `OR_PROVIDER_ALLOW` default: `qwen`, `deepseek`, `anthropic`, `google`,
  `moonshotai`, `nvidia`, `openai`, `perplexity`, `x-ai`, `z-ai`,
  `bytedance-seed`, `meta-llama`, `mistralai`, `microsoft`. Applies to
  commercial, free, image, audio, speech and rerank models, never `local/`.
- `OR_MODEL_EXCLUDE`: `provider/model` also matches its `:free` variant;
  `manage.sh team sync` then drops excluded models from team lists.
- `OR_OPEN_WEIGHT` default: `openai/gpt-oss-*`, `google/gemma-*`,
  `meta-llama/*`, `nvidia/nemotron-*`, `deepseek/*`, `z-ai/*`,
  `moonshotai/*`, `qwen/qwen3-coder*`, `qwen/qwen3.5-*`, `qwen/qwen3.6-*`,
  `qwen/qwen3-vl-*`, `qwen/qwen4-35b-a3b`, `qwen/qwen3-14b`,
  `mistralai/mistral-nemo`, `mistralai/ministral-*`,
  `mistralai/mistral-small-*`, `mistralai/voxtral-*`, `microsoft/phi-4`.
- `OR_OPEN_WEIGHT_QUANTIZATIONS` default: `int4,int8,fp4,fp6,fp8,fp16,bf16,fp32`.
- `OR_PROVIDER_PIN`: `pattern=Provider[|Provider]`, comma separated, e.g.
  `anthropic/*=Anthropic,moonshotai/kimi-k3=Wafer`; an ineligible pin is
  ignored with a warning.

### Concurrency gate

| Variable | Default | Effect |
|---|---|---|
| `CONCURRENCY_GATE_CAPS` | `max_inflight` | JSON `{"local/<id>": n}`; `0` off |
| `CONCURRENCY_GATE_TTL` | `1.5` | Poll interval, s; `Retry-After` is 2× |
| `CONCURRENCY_GATE_SCRAPE_TIMEOUT` | `1.0` | Timeout of one metrics request |
| `CONCURRENCY_GATE_DEBUG` | empty | `1` logs decisions |
| `CONCURRENCY_GATE_FORCE` | empty | Models always answered 429 (tests) |

### Config generation (shell only)

| Variable | Default | Effect |
|---|---|---|
| `KLOUDLLM_OR_VARIANT` | `:floor` | Chat route suffix: `:nitro`, or empty |
| `KLOUDLLM_PRE_CALL_HEADROOM` | `4096` | Tokens held back from local contexts |

## 6. GPU node `.env`

Next to `compose.node.yml` on each node. `setup.sh nodes add` seeds it with
the orchestrator's `HF_TOKEN`, `KLOUDLLM_IMAGE_*`, `GPU_EXPORTER_PORT` and the
node's `models_root`. Every later `setup.sh nodes` run keeps those keys equal
to the orchestrator's: set or clear them there, not on the node. A changed
`GPU_EXPORTER_PORT` restarts the node's gpu-exporter.
`node.sh install` alone creates it from `.env.node.example`.

| Variable | Default | Notes |
|---|---|---|
| `HF_TOKEN` | the orchestrator's | Gated repositories |
| `VLLM_MODELS_ROOT` | `/var/lib/vllm/models` | Keep equal to `models_root` |
| `VLLM_IMAGE` | `kloudllm-vllm:local` | Built by `install`; another value is kept |
| `VLLM_BASE_IMAGE` | empty: `v0.36.0` | Upstream; `install --image` pins |
| `VLLM_BASE_DIGEST` | empty | Its digest, recorded by `install` |
| `VLLM_OMNI_IMAGE` | empty: `v0.30.0` | vllm-omni; `--omni-image` pins |
| `VLLM_IMAGE_PINNED` | empty | `1`: set by `install --image` |
| `VLLM_OMNI_PINNED` | empty | `1`: set by `--omni-image` |
| `NODE_API_KEY` | empty | Written by the orchestrator's `apply` |
| `GPU_EXPORTER_PORT` | `9835` | |

Pin through `setup.sh nodes install --image <tag>` (or `--omni-image`), not
by hand: an image without its `*_PINNED` mark is dropped at the next install.
`--unpin` follows the repo again ([upgrading](operations.md#upgrading)).

## 7. Shell-only variables

| Variable | Default | Effect |
|---|---|---|
| `KLOUDLLM_NODES_FILE` | `./nodes.yaml` | The nodes file |
| `KLOUDLLM_VLLM_WAIT_TIMEOUT` | 1200 s | Wait for model servers before config generation |
| `KLOUDLLM_VLLM_WAIT_INTERVAL` | 10 s | Probe interval |
| `KLOUDLLM_NO_AUTOINSTALL` | | `1`: no apt install of PyYAML |
| `KLOUDLLM_LEDGER_DIR` | `data/ledger` | Where `manage.sh` keeps issued keys |
| `YES` | | `1`: no confirmation (`clean`, `nodes apply/remove`) |
