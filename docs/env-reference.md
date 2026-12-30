# Environment variables

```bash
./scripts/gen-env.sh           # create .env (mode 600) with generated secrets
./scripts/gen-env.sh --fill    # fill only empty or change-me-* secrets
./scripts/gen-env.sh --force   # recreate all; old file kept as .env.bak.<time>
```

- Secret values are never printed.
- The database keeps the password it was created with: after `--force` or a
  refill of `LITELLM_DB_PASSWORD`, restore the old value or reset the
  database.
- What runs on the GPU nodes is `nodes.yaml`, not `.env`
  ([models and nodes](models.md#nodesyaml)).

## 1. Filled in by a human

| Variable | Value | For |
|---|---|---|
| `OPENROUTER_API_KEY` | `sk-or-v1-...` | OpenRouter models and twins |
| `HF_TOKEN` | token | Gated repositories (`nodes check`, node downloads) |
| `VLLM_ENDPOINTS` | `URL,id=URL` | vLLM servers outside `nodes.yaml` |
| `IMAGE_ENDPOINTS` | `id=URL,...` | vllm-omni image servers outside `nodes.yaml` |
| `OR_*` | [section 5](#5-litellm) | OpenRouter registration and routing |

- `setup.sh` needs `OPENROUTER_API_KEY` or a GPU node (`nodes.yaml` or a
  server in `.env`).
- `VLLM_ENDPOINTS`: a bare URL is asked what it serves; `id=URL` is
  registered even while down.

## 2. Written from nodes.yaml

Do not edit. `setup.sh nodes apply`, `up`, `all` and `config` rewrite them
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
| `LITELLM_NUM_WORKERS` | `4` | ~600 MB of RAM each |
| `KLOUDLLM_IMAGE_NS` | `boanlab` | Images `<NS>/kloudllm-*:<TAG>` |
| `KLOUDLLM_IMAGE_TAG` | `latest` | |

`setup.sh` pulls the images; `setup.sh all --build` builds the working tree's;
`./scripts/build-push-images.sh` publishes to another registry.

## 4. Generated secrets

Filled in by `gen-env.sh`; keep these formats if you set them yourself.

| Variable | Format | Used by |
|---|---|---|
| `LITELLM_MASTER_KEY` | `sk-` + 64 hex | `manage.sh`, admin UI (user `admin`); operator only |
| `LITELLM_DB_PASSWORD` | 32 hex | LiteLLM's postgres |
| `LITELLM_DB_USER` | string | Postgres user; compose default `litellm` |
| `NODE_API_KEY` | `node-` + 48 hex | Model servers' `/v1` (vLLM `--api-key`) |
| `METRICS_KEY` | 64 hex | Gateway `/metrics/*` (`X-Metrics-Key`) |

- Admin UI: `http://<host>:<GATEWAY_PORT>/litellm/ui/`.
- `METRICS_KEY`: hex only, 32+ characters, or the gateway denies all of
  `/metrics`; compose will not start the gateway without it.
- Rotating `NODE_API_KEY`: change it in `.env`,
  `./scripts/setup.sh nodes apply` (writes each node's `.env`), then
  `docker compose up -d litellm`.

## 5. LiteLLM

| Variable | Default |
|---|---|
| `LITELLM_LOG` | `INFO` |
| `LITELLM_URL` | `http://localhost:<GATEWAY_PORT>/litellm` |

### OpenRouter catalogue and routing

Read from the shell first, then `.env`. See [models](models.md#openrouter).

| Variable | Default | Effect |
|---|---|---|
| `OR_PROVIDER_ALLOW` | list below | Providers registered; `*` all; empty = default |
| `OR_MODEL_EXCLUDE` | empty | `provider/`, `provider/model` or glob to drop |
| `OR_OPEN_WEIGHT_POLICY` | `off` | `strict`: [run policy](models.md#run-policy) |
| `OR_OPEN_WEIGHT` | list below | Globs strict treats as open-weight |
| `OR_OPEN_WEIGHT_QUANTIZATIONS` | `int4,int8,fp4,fp6,fp8,fp16,bf16,fp32` | Sent under strict |
| `OR_PROVIDER_PIN` | empty | `pattern=Provider[\|Provider]`, comma separated |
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
- `OR_PROVIDER_PIN` example: `anthropic/*=Anthropic,moonshotai/kimi-k3=Wafer`;
  an ineligible pin is ignored with a warning.

### Concurrency gate

| Variable | Default | Effect |
|---|---|---|
| `CONCURRENCY_GATE_CAPS` | each `max_inflight` (256) | JSON `{"local/<id>": n}`; `0` disables |
| `CONCURRENCY_GATE_TTL` | `1.5` | Seconds between polls; `Retry-After` is twice it |
| `CONCURRENCY_GATE_SCRAPE_TIMEOUT` | `1.0` | Timeout of one metrics request |
| `CONCURRENCY_GATE_DEBUG` | empty | `1` logs decisions |
| `CONCURRENCY_GATE_FORCE` | empty | Models answered 429 regardless (testing) |

### Config generation (shell only)

| Variable | Default | Effect |
|---|---|---|
| `KLOUDLLM_OR_VARIANT` | `:floor` | Chat route suffix: `:nitro`, or empty |
| `KLOUDLLM_PRE_CALL_HEADROOM` | `4096` | Tokens held back from local contexts |
| `KLOUDLLM_ENV_FILE` | repo `.env` | Test override |
| `KLOUDLLM_LITELLM_CONFIG_FILE` | repo path | Test override |
| `KLOUDLLM_LITELLM_CONFIG_EXAMPLE` | repo path | Test override |

## 6. GPU node `.env`

Next to `compose.node.yml` on each node. `node.sh install` creates it from
`.env.node.example`; `setup.sh nodes ...` seeds a missing one with the
orchestrator's `HF_TOKEN`, `KLOUDLLM_IMAGE_*`, `GPU_EXPORTER_PORT` and the
node's `models_root`.

| Variable | Default | Notes |
|---|---|---|
| `HF_TOKEN` | empty | Gated repositories for `node.sh download` |
| `VLLM_MODELS_ROOT` | `/var/lib/vllm/models` | Keep equal to `models_root` |
| `VLLM_IMAGE` | `kloudllm-vllm:local` | Built by `install`; another value is kept as an override |
| `VLLM_BASE_IMAGE` | `vllm/vllm-openai:v0.36.0` | Upstream image |
| `VLLM_BASE_DIGEST` | empty | Its digest, recorded and pinned by `install` |
| `VLLM_OMNI_IMAGE` | `vllm/vllm-omni:v0.30.0` | Image and speech models |
| `NODE_API_KEY` | empty | Written by the orchestrator's `apply` |
| `GPU_EXPORTER_PORT` | `9835` | |

`node.sh install --reinstall --image <tag>` moves to another upstream image.

## 7. Shell-only variables

| Variable | Default | Effect |
|---|---|---|
| `KLOUDLLM_NODES_FILE` | `./nodes.yaml` | The nodes file |
| `KLOUDLLM_VLLM_WAIT_TIMEOUT` | 1200 s | Wait for model servers before config generation |
| `KLOUDLLM_VLLM_WAIT_INTERVAL` | 10 s | Probe interval |
| `KLOUDLLM_NO_AUTOINSTALL` | | `1`: no apt install of PyYAML |
| `KLOUDLLM_LEDGER_DIR` | `data/ledger` | Where `manage.sh` keeps issued keys |
| `YES` | | `1`: skip confirmations of `clean` and `nodes apply` |
