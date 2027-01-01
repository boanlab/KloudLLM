# Models and nodes

What a GPU node can run, what it does run, and what LiteLLM registers.
First bring-up: [README](../README.md). Clients: [API](api.md).

## Where things are defined

| File | Holds |
|---|---|
| `kloudllm/models.yaml` | The catalogue: every model a node can run |
| `nodes.yaml` (untracked) | What runs where ([template](../nodes.example.yaml)) |
| `scripts/lib.sh` | OpenRouter model lists and declared prices |
| `services/litellm/config.yaml` | Generated; seeded from `config.yaml.example` |

## The catalogue

| Id | Runner / API | Port | Role |
|---|---|---:|---|
| `qwen3.8-27b` | generate / chat | 8001 | Chat, vision, coding |
| `qwen3.8-flash` | generate / chat | 8004 | Quality and judging |
| `bge-m3` | pooling / embedding | 8003 | Embeddings |
| `bge-reranker-v2-m3` | pooling / rerank | 8009 | Reranking |
| `whisper-large-v3` | transcription | 9000 | Transcription |
| `z-image-turbo` | image (vllm-omni) | 8091 | Fast text-to-image |
| `qwen-image-2512` | image (vllm-omni) | 8092 | Text-to-image, better layout |
| `qwen-image-edit-2511` | image (vllm-omni) | 8093 | Edits an input picture |
| `qwen3-tts` | speech (vllm-omni) | 8094 | Speech synthesis |

- **`qwen3.8-27b`**: NVFP4, dense, 262144 context, MTP 5. Deployment default
  `presence_penalty` 1.0.
- **`qwen3.8-flash`**: Qwen3.8-Flash-Next, NVFP4 MoE with a 48 GiB FP8 PLE
  table, 131072 context, MTP 2. Takes a GB10 or an RTX PRO 6000 to itself.
  The table is read from the checkpoint on GB10 (`args_by_class.gb10`:
  `--engram-config '{"disk_offload": true}'`) and pinned in host RAM on a
  discrete card, which then needs 64 GiB of RAM. Deployment default
  `temperature` 0.4.
- **`bge-m3`**: 1024 dimensions, 8K context.
- **`whisper-large-v3`**: 448-token decoder window; longer clips are split.
- **`qwen3-tts`**: ten languages incl. Korean and English, nine voices.

Thinking on the chat models is off by default; a request can turn it on
([API](api.md#thinking-on-local-models)).

### Catalogue fields

Runners `image` and `speech` run on vllm-omni, the rest on vLLM.

| Field | Default | Effect |
|---|---|---|
| `id` | required | `local/<id>`: LiteLLM name and vLLM served name |
| `hf_repo` | required | Repository `node.sh download` fetches |
| `dir` | `id` | Checkpoint directory under `models_root` |
| `port` | required | Host port of the first instance on a node |
| `runner` | `generate` | `generate`, `pooling`, `transcription`, `image`, `speech` |
| `api` | from `runner` | `chat`, `embedding`, `rerank`, or the runner's kind |
| `edits` | `false` | Image model that edits a picture (`/v1/images/edits`) |
| `max_len` | native | Default `--max-model-len` |
| `gpu_util` | estimate | Number, or map by class (`{gb10: 0.55, default: 0.9}`) |
| `tensor_parallel` | `1` | Default `--tensor-parallel-size` |
| `concurrent_sessions` | `4` | Full-length sessions the KV estimate assumes |
| `weight` | measured | Resident weight size; required for vllm-omni |
| `activation` | 10 GiB | 2 GiB for pooling; capped at 12% of the card |
| `gpu_classes` | any | `gb10`, `rtx5090`, `pro5000`, `pro6000` |
| `arches` | any | `amd64` or `arm64` |
| `start_period` | `300` | Health-check grace after a start, seconds |
| `args` | none | The model's vLLM flags |
| `args_by_class` | none | Flags by card class, `default` for the rest |
| `env` | none | Container environment |
| `openrouter` | none | OpenRouter twin's slug |
| `timeout` | LiteLLM's | Request timeout, seconds |
| `max_inflight` | `256` | Requests per server before 429 `local_saturated` |
| `presence_penalty` | none | Deployment default; the request's value wins |
| `temperature` | none | Deployment default; the request's value wins |

## Deploying

```bash
./scripts/setup.sh deploy qwen3.8-27b --dry-run  # fit only, nothing changed
./scripts/setup.sh deploy qwen3.8-27b bge-m3     # anywhere it fits
./scripts/setup.sh deploy whisper-large-v3 --node 12
./scripts/setup.sh undeploy bge-m3               # every node, or --node
./scripts/setup.sh models                        # what runs where
```

`deploy`, per model:

1. Probes every node not on `hold` (or the `--node` one) and charges the
   model beside what is already there ([GPU memory](gpu-memory.md)).
2. Picks the node, and on a multi-card node the card, with the most memory
   left. Card class and architecture limits (`gpu_classes`, `arches`) apply.
3. Only if the full context fits nowhere, halves `max_len` down to 8192
   until it fits (KV-bearing models).
4. Writes `nodes.yaml`, downloads the weights, applies the node, registers
   the model with LiteLLM. A failed download restores `nodes.yaml`.

- `--dry-run` stops after step 3: the node, card, memory charged and left,
  or per node why it does not fit.
- Weights come from Hugging Face (`hf_repo`) into the node's `models_root`;
  gated repositories need `HF_TOKEN` in `.env`. A rerun resumes them.
- A model already deployed is applied again (the way to retry a failed
  start); `--node <other node>` adds a copy on that node.

`undeploy` stops the instances and unregisters them.

## nodes.yaml

`setup.sh nodes add/remove`, `deploy` and `undeploy` write it (comments are
not kept; the previous file is `nodes.yaml.bak`). After a hand edit:
`nodes apply` (it checks the fit first); examples in
[operations](operations.md#changing-a-deployed-model).

```yaml
defaults:
  remote_dir: KloudLLM        # relative to the SSH user's home
  models_root: /var/lib/vllm/models

nodes:
  - id: '11'               # written by nodes add
    host: ops@10.0.0.11    # SSH target
    gpu: pro6000           # for check --offline; probed otherwise
    cards: 1
    card_memory: 95.6GiB
    models:
      - id: qwen3.8-27b
        max_len: 131072
        gpu_util: 0.66
      - bge-m3             # an id alone takes the catalogue's defaults
```

| Node field | Effect |
|---|---|
| `id` | `--node` name; set when added (last octet or hostname) |
| `host` | SSH target |
| `address` | What the containers call; default `host` minus `user@` |
| `gpu`, `cards`, `card_memory` | Card class, count, memory per card, for `check --offline` |
| `models` | Instances: an id, or a mapping (below) |
| `hold` | Metrics only: not checked, started, stopped, routed |
| `gpu_exporter` | Default `true`; also settable in `defaults` |
| `remote_dir`, `models_root` | Per node, over `defaults` |

| Instance field | Effect |
|---|---|
| `id` | Catalogue id (required) |
| `name` | Container `kloudllm-<name>`; default id, then `<id>-2` |
| `port` | Host port; default the catalogue's (unique per node) |
| `cards` | CUDA ordinals; default `0..tensor_parallel-1` |
| `max_len`, `gpu_util` | Over the catalogue's |
| `tensor_parallel`, `concurrent_sessions` | Over the catalogue's |
| `args` | Extra vLLM flags, after the catalogue's |
| `env` | Extra container environment |

Unknown fields or ids, duplicate names or ports, and `cards` that disagree
with `tensor_parallel` or the card count are errors.

### What apply does

`./scripts/setup.sh nodes apply [--node <id>]`:

1. Checks the fit on every node; a node that does not fit stops the apply
   unless `--force` ([GPU memory](gpu-memory.md)). Unreachable nodes are
   skipped.
2. Asks for confirmation (`-y`, or `YES=1`).
3. Per node: writes `compose.node.yml` into `remote_dir`, starts, restarts or
   removes the instances and waits for their `/health`.
4. Writes the endpoint keys into `.env`, regenerates the LiteLLM config and
   restarts what changed.

Exit 3: applied, but a node failed or was skipped
([troubleshooting](troubleshooting.md#nodes-apply-reports-failures)).
`python3 -m kloudllm render --node <id>` prints the compose file without
applying.

### Adding a model

1. An entry in `kloudllm/models.yaml`: `id`, `hf_repo`, a free `port`,
   `runner`, `args` (vllm-omni also `weight`).
2. Check the calculated fit, then deploy:

   ```bash
   ./scripts/setup.sh deploy <id> --dry-run
   ./scripts/setup.sh deploy <id>
   ```

   For a measured run: [live check](gpu-memory.md#the-live-check).

## What LiteLLM registers

`gen-litellm-config.sh` reads the servers from `.env`:

| Key | Written by | Holds |
|---|---|---|
| `NODE_ENDPOINTS` | `setup.sh` | Non-image instances, `id=URL` |
| `NODE_IMAGE_ENDPOINTS` | `setup.sh` | Image instances, `id=URL` |
| `VLLM_ENDPOINTS` | you | vLLM servers: `id=URL` or a bare URL |
| `IMAGE_ENDPOINTS` | you | vllm-omni image servers, `id=URL` |

A bare URL is asked what it serves.

One deployment per server under `local/<id>`, with
`api_key: os.environ/NODE_API_KEY` and zero cost:

| API | `litellm_params.model` | `model_info` |
|---|---|---|
| chat | `hosted_vllm/<served name>` | below; tool calling on |
| embedding | `hosted_vllm/<served name>` | `mode: embedding` |
| rerank | `hosted_vllm/<served name>` | `mode: rerank` |
| transcription | `openai/<served name>` | `mode: audio_transcription` |
| speech | `openai/<served name>` | `mode: audio_speech` |
| image | `openai/<served name>` | `mode: image_generation`, `timeout: 600` |

- **chat** `model_info`: `max_input_tokens` (the server's `max_model_len`
  less `KLOUDLLM_PRE_CALL_HEADROOM`, 4096; 32768 if it does not answer),
  `kloudllm_max_inflight`, `kloudllm_openrouter_twin`, and
  `kloudllm_kv_cache` / `kloudllm_engine` as the server reports them.
- **image**: `kloudllm_draws_images` or `kloudllm_edits_images`.
- A server not answering is registered at every configured URL.
- A `VLLM_ENDPOINTS` model outside the catalogue registers as chat under
  `local/<served name without org>`.
- Several servers of one model: one name, router `least-busy`.
- `router_settings.fallbacks` is always empty.
- `general_settings.store_prompts_in_spend_logs: false` is enforced on every
  run: usage and cost are logged, prompts and responses are not.

LiteLLM reads its config only at start. `setup.sh` restarts it when the file
changed; after running `gen-litellm-config.sh` by hand, restart it yourself:

```bash
docker compose restart litellm
```

## OpenRouter

Needs `OPENROUTER_API_KEY`. Lists in `scripts/lib.sh`:

| Variable | Models | Called on |
|---|---|---|
| `<PROVIDER>_MODELS` | Commercial chat, `<provider>/<id>` | `/v1/chat/completions` |
| `OR_IMAGE_MODELS` | Image generation | `/v1/chat/completions` |
| `OR_IMAGES_API_MODELS` | Image generation (Qwen) | `/v1/images/generations` |
| `OR_AUDIO_MODELS` | Audio generation (streaming) | `/v1/chat/completions` |
| `OR_SPEECH_MODELS` | Speech | `/v1/audio/speech` |
| `OR_RERANK_MODELS` | Rerank | `/v1/rerank` |

- **Providers**: `OPENAI`, `ANTHROPIC`, `GOOGLE`, `XAI`, `PERPLEXITY`,
  `MISTRALAI`, `META_LLAMA`, `NVIDIA`, `DEEPSEEK`, `ZAI`, `MOONSHOTAI`,
  `QWEN`, `BYTEDANCE_SEED`, `MICROSOFT`. `TENCENT`, `XIAOMI`, `MINIMAX` are
  declared but registered only if `OR_PROVIDER_ALLOW` lists them.
- **Chat routes**: `openrouter/<provider>/<id>:floor` (cheapest provider;
  `KLOUDLLM_OR_VARIANT` changes the suffix: `:nitro`, or empty).
- **Twins**: each catalogue chat model's `openrouter:` slug registers the
  same way, with tool calling declared, whether or not a node serves it.
- **Image and audio** (except the Images API pair) are chat-shaped
  (`modalities`): LiteLLM v1.116.0 sends `/v1/images/generations` for them
  without `modalities`, and no image comes back.
- **Images API pair**: `kloudllm_images_api: true`, priced per picture
  (`output_cost_per_image`): turbo 0.0184, pro 0.075 (OpenRouter bills pro
  0.04 at small sizes, so the log may exceed the bill).
- **Speech**: `kloudllm_speech_endpoint: true`, priced per input character;
  LiteLLM skips whitespace, so the log runs slightly under the bill. Without
  `response_format` the answer is raw PCM (24 kHz mono, no header).
- **Rerank**: `hosted_vllm/<id>` with `api_base: https://openrouter.ai/api/v1`
  (LiteLLM has no OpenRouter rerank route).
- Video generation is not offered.

### Pricing

- Local and `:free` models: 0.
- Other OpenRouter models: the live catalogue price, read once per run and
  overlaid on the declared tables (`MODEL_PRICE_IN_PM`/`_OUT_PM`,
  `OR_TWIN_PRICE_*`), which apply when the catalogue is unreachable.
- Speech (`MODEL_SPEECH_PER_CHAR`), rerank (`MODEL_RERANK_IN_PM`) and the
  Images API pair (`MODEL_IMAGE_PER_IMAGE`): declared prices only.
- Per-clip audio models: price read from the model description.

`./scripts/gen-litellm-config.sh --check-prices` compares declared and live
prices, writes nothing, and reports ids gone from the catalogue as `GONE`.

### Free models

Read from the live catalogue on each run (`or_free_models` in `lib.sh`): zero
price both ways, text output, `:free` suffix, no guardrail models, providers
in `OR_PROVIDER_ALLOW`. Nothing is added if the query fails.

### Catalogue capabilities

From the live catalogue: `max_input_tokens`, `supports_vision`,
`supports_function_calling: false` when `tools` is unsupported, and for
models taking `reasoning_effort`: `supports_reasoning`,
`kloudllm_reasoning_efforts`, `kloudllm_reasoning_default`,
`kloudllm_reasoning_mandatory`.

### Provider allowlist and exclusions

Every OpenRouter list above passes `OR_PROVIDER_ALLOW` and
`OR_MODEL_EXCLUDE` ([env-reference](env-reference.md#5-litellm)); twins
follow only the run policy; `local/*` is never filtered.

```bash
OR_MODEL_EXCLUDE=tencent/*,liquid/*,recursive/*,thinkingmachines/*
```

Deleting a model from `config.yaml` by hand does not last; exclude it here.
The generator logs what it left out; `manage.sh team sync` drops those from
team model lists.

### Run policy

Off by default. Set in `.env` (or the shell), then `./scripts/setup.sh config`.

| Setting | Effect |
|---|---|
| `OR_OPEN_WEIGHT_POLICY=strict` | Open-weight: ZDR, known quant only |
| `OR_PROVIDER_PIN=<model>=<provider>` | Fixed provider, no fallback |
| `OR_ZDR_ONLY=1` | ZDR everywhere; others left out |

- Strict: a model with no such endpoint is left out (logged). It sends
  `provider` with `zdr: true`, `quantizations: [...]`,
  `allow_fallbacks: true`; closed models are unaffected.
- Pin: sends `provider.order` with `allow_fallbacks: false` and drops
  `:floor`, e.g. `moonshotai/kimi-k3=Wafer`; an ineligible pin is ignored
  with a warning.
- ZDR only: `provider.zdr: true` on every model; models without a ZDR
  endpoint are left out.
- Recorded per model: `kloudllm_run_policy`, `kloudllm_provider_pinned`,
  `kloudllm_quantization`, `kloudllm_zdr`, at generation time; regenerate
  after a provider changes.

```bash
scripts/or-endpoints.sh --summary          # eligible endpoints per model
scripts/or-endpoints.sh 'moonshotai/*'     # provider, quant, price, ZDR
scripts/or-endpoints.sh --all 'z-ai/*'     # include ineligible ones
```

`or-endpoints.sh` is read-only and needs no key; confirm a result on the
OpenRouter model page before relying on it.

Streamed responses keep the answering provider's name.

### Commercial defaults

| Need | Model | Declared $/1M in / out |
|---|---|---|
| Bulk, cost first | `openai/gpt-6-luna` | 0.10 / 0.50 |
| Coding | `openai/gpt-5.3-codex` | 1.75 / 14 |
| Coding | `qwen/qwen3-coder` | 0.30 / 1.00 |
| Search with page reading | `perplexity/sonar-pro` | 3 / 15 |
| Speech generation | `openai/gpt-audio-mini` | 0.60 / 2.40 audio |
| Twin of `qwen3.8-27b` | `qwen/qwen3.8-27b` | 0.06 / 1.96 |
| Twin of `qwen3.8-flash` | `qwen/qwen3.8-flash` | 0.15 / 0.47 |
