# API

How a client calls KloudLLM. Everything goes through the gateway
(`services/gateway/Caddyfile`) on `GATEWAY_PORT` (default 8080), which must
stay inside a private network.

| Path | Upstream | Authentication |
|---|---|---|
| `/v1/*` | LiteLLM, OpenAI-compatible | LiteLLM key |
| `/litellm/*` | LiteLLM admin API, UI (`/ui/`) and `/v1/*` | LiteLLM key; admin: master or `--admin` key |
| `/metrics/*` | metrics-shim: GPU-node Prometheus text | `X-Metrics-Key: <METRICS_KEY>` |
| `/portal*` | the [portal](portal.md); `/` redirects there | none |
| `/health` | the gateway itself | none |

- Keys go in `Authorization: Bearer sk-...`.
- Anything else: `404 {"error":"unknown path"}`. Responses stream.
- 403 at the gateway: LiteLLM's `/health` (calls every deployment),
  `/health/*` except `liveliness`, `liveness`, `readiness`, `/debug/*`,
  `/memory-usage*`. Run them inside the container:

  ```bash
  docker exec -i kloudllm-litellm python3 - <<'EOF'
  import os, urllib.request as u
  key = os.environ["LITELLM_MASTER_KEY"]
  req = u.Request("http://localhost:8000/health",
                  headers={"Authorization": "Bearer " + key})
  print(u.urlopen(req, timeout=300).read().decode())
  EOF
  ```

## Endpoints

All `POST` except `/v1/models`; the `model` field picks the model. Claude
Code uses `/v1/messages`, Codex `/v1/responses`.

| Endpoint | Models | Example |
|---|---|---|
| `/v1/chat/completions` | chat; OpenRouter image and audio | `local/qwen3.8-27b` |
| `/v1/messages` | chat, Anthropic API | `local/qwen3.8-27b` |
| `/v1/responses` | chat, Responses API | `local/qwen3.8-27b` |
| `/v1/embeddings` | embedding | `local/bge-m3` |
| `/v1/rerank` | rerank | `local/bge-reranker-v2-m3` |
| `/v1/audio/transcriptions` | transcription (multipart) | `local/whisper-large-v3` |
| `/v1/audio/speech` | speech | `local/qwen3-tts` |
| `/v1/images/generations` | image | `local/z-image-turbo` |
| `/v1/images/edits` | image edit (multipart) | `local/qwen-image-edit-2511` |
| `/v1/models` (GET) | names the key may use | |

OpenRouter models on the non-chat endpoints:

- **rerank**: `qwen/qwen3-reranker-8b`.
- **audio/speech**: `qwen/qwen-audio-3.1-tts-next`.
- **images/generations**: `qwen/qwen-image-2.1-turbo`,
  `qwen/qwen-image-3-pro`. Other OpenRouter image models use
  chat/completions.

```bash
KEY=sk-...                      # manage.sh app create
BASE=http://<host>:8080/v1

curl -s $BASE/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/qwen3.8-27b",
       "messages":[{"role":"user","content":"안녕"}]}'

curl -s $BASE/rerank \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/bge-reranker-v2-m3","query":"수도",
       "documents":["서울은 한국의 수도다.","부산은 항구 도시다."],
       "top_n":1}'

curl -s $BASE/audio/transcriptions \
  -H "Authorization: Bearer $KEY" \
  -F model=local/whisper-large-v3 -F file=@talk.wav

curl -s $BASE/audio/speech \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/qwen3-tts","input":"안녕하세요.","voice":"sohee"}' \
  --output out.wav

curl -s $BASE/images/generations \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/z-image-turbo","prompt":"a red circle",
       "size":"1024x1024"}' \
  | jq -r '.data[0].b64_json'

curl -s $BASE/images/edits \
  -H "Authorization: Bearer $KEY" \
  -F model=local/qwen-image-edit-2511 -F image=@in.png \
  -F prompt='make it blue' | jq -r '.data[0].b64_json'
```

### Speech

- Fields: `input`, `voice`, `response_format` (`wav` default, `mp3`, `flac`,
  `pcm`, `opus`).
- `qwen3-tts` voices: `vivian`, `ryan`, `aiden`, `dylan`, `eric`,
  `ono_anna`, `serena`, `sohee`, `uncle_fu`.
- `qwen/qwen-audio-3.1-tts-next`: omit `voice` for the default voice; always
  set `response_format`, else the answer is raw PCM without a header.
- `Content-Type` is always `audio/mpeg`; trust `response_format` instead.

## Model names

| Name | What it is | Cost |
|---|---|---|
| `local/<id>` | GPU-node model or `VLLM_ENDPOINTS` server | 0 |
| `<provider>/<id>` | An OpenRouter model | OpenRouter's price |
| `<provider>/<id>:free` | A free OpenRouter model | 0 |

- `local/<id>` exists only while a server is listed for it; several servers
  share one name (`least-busy`).
- **OpenRouter twin**: a local chat model's OpenRouter counterpart under its
  own slug (`qwen/qwen3.8-27b` for `local/qwen3.8-27b`), registered whenever
  `OPENROUTER_API_KEY` is set. A `local/*` request never goes to OpenRouter.
- Local embedding, rerank, transcription, speech and image models have no
  twin.

### `model_info`

`GET /litellm/model/info` (or `/v1/model/info`). Fields KloudLLM writes:

| Field | On | Meaning |
|---|---|---|
| `mode` | non-chat | Endpoint type, e.g. `embedding` |
| `kloudllm_openrouter_twin` | local chat | Twin's name; absent: no twin |
| `kloudllm_max_inflight` | local chat | Requests per server before 429 |
| `kloudllm_draws_images` | local image | Generates a picture |
| `kloudllm_edits_images` | local image | Edits a picture |
| `kloudllm_kv_cache` | local chat | KV cache dtype |
| `kloudllm_engine` | local chat | Engine version |
| `kloudllm_images_api` | OpenRouter image | Call on `/v1/images/generations` |
| `kloudllm_speech_endpoint` | OpenRouter speech | Call on `/v1/audio/speech` |
| `max_input_tokens` | chat | Context less 4096 tokens |
| `supports_*` | chat | Tools, tool choice, vision, reasoning |
| `kloudllm_reasoning_*` | OpenRouter | Efforts, default, mandatory |
| `kloudllm_run_policy` and related | OpenRouter | [Run policy](models.md#run-policy) |
| `*_cost_per_token` | all | 0 for local and free |

`litellm_params.api_base` is included, so any key reading `/model/info` sees
node URLs; the gateway strips only the `X-Litellm-Model-Api-Base` header.

## Thinking on local models

Off by default; a request turns it on for itself
(`callbacks/local_thinking.py`):

| Field | On | Off |
|---|---|---|
| `reasoning_effort` | `low`, `medium`, `high` | `none`, `minimal` |
| `thinking` (`/v1/messages`) | `{"type": "enabled"}`, `adaptive` | `{"type": "disabled"}` |
| `chat_template_kwargs` | `{"enable_thinking": true}` | `false` |

Reasoning returns in `reasoning_content`, or a `thinking` block on
`/v1/messages`. `/v1/responses` ignores the switch: thinking stays off.

## Saturation: 429 `local_saturated`

The concurrency gate (`callbacks/concurrency_gate.py`) polls each local chat
model's vLLM `/metrics` every `CONCURRENCY_GATE_TTL` s (1.5). When every
readable server has `kloudllm_max_inflight` requests running or any waiting,
the request is refused before routing:

```
HTTP/1.1 429
Retry-After: 3
X-KloudLLM-Error: local_saturated

{"error": {"type": "local_saturated", "code": "429", "param": "model",
           "message": "local/qwen3.8-27b is at capacity"}}
```

- Tell it from key/team rate limits (also 429) by `error.type` or the header.
- Client choice: retry after `Retry-After`, or call `kloudllm_openrouter_twin`.
- No readable server: the request passes.
- Non-chat models are not gated.
- `/v1/messages`: 429 with `error.type` `rate_limit_error`, no headers; only
  the message "`<model> is at capacity`" identifies it.
- Settings: `CONCURRENCY_GATE_*` ([env-reference](env-reference.md#5-litellm)).

A node that is down: LiteLLM retries (`num_retries: 2`) and cools it down;
there are no router fallbacks.

## Refused fields: 400 `field_not_allowed`

`callbacks/request_guard.py` refuses, on every route before routing:
`fallbacks` and other `*_fallbacks`, `mock_timeout`, `api_key`,
`custom_llm_provider`, `extra_body`, OpenRouter's `models`, `route`,
`provider`, `transforms`, and rerank's `max_chunks_per_doc`.

- Answer: 400, `error.type` and header `X-KloudLLM-Error` `field_not_allowed`,
  `error.param` the field.
- `/v1/rerank`: no header. `/v1/messages`: no header, `error.type`
  `invalid_request_error`.
- LiteLLM answers 401 `auth_error` itself first ("… is not allowed in request
  body") for `api_base`, `base_url`, `user_config`, `model_list` and any
  `*_cost_per_*`; it silently drops `mock_response` and `mock_tool_calls`.

## Keys

The master key (`LITELLM_MASTER_KEY`) stays with the operator. Each
application gets a team and a key:

```bash
./scripts/manage.sh app create --name kloudchat \
  [--admin] [--budget 500] [--rpm 600] [--models a,b]
./scripts/manage.sh app rotate --name kloudchat   # new key, old revoked
./scripts/manage.sh app list
./scripts/manage.sh app delete --name kloudchat   # keys, team, ledger
```

- **Access**: no key or an unknown key: 401. A model outside the team's
  list: 403. `GET /v1/models` lists what the key may call.
- **Team** `app-<name>`: no `--models` means every model, now and later. A
  list stays as given:
  - `manage.sh team models --id <id> --models a,b` replaces it (`all` lifts it).
  - `manage.sh team sync` drops retired models.
- **Key** `app-<name>-key`: carries the team's budget and `--rpm`/`--tpm`.
  Without limits it gets the ceiling `upperbound_key_generate_params` (5000
  RPM, 10M TPM); a team limit above it is capped with a warning.
- **User and service keys** (`manage.sh key issue`): 500 RPM, 1M TPM unless
  `--rpm`/`--tpm`.
- **Plain app key**: models, `/v1/models`, `/model/info`, its team. Refused
  `/user/*`, `/key/generate`, `/team/member_*`.
- **`--admin`**: the key's owner is user `app-<name>` with `proxy_admin`, so
  the app can create users, keys and budgets. It can do anything the master
  key can; rotate or revoke it like any key. (Team admin needs LiteLLM
  Enterprise.)
- **Ledger**: the plaintext key is printed once and kept in
  `data/ledger/keys.json` (mode 600).

### Usage

Spend is logged per key, team and user: local at 0, OpenRouter at its price.
Prompts and responses are not stored.

```bash
./scripts/manage.sh user usage [--user <email>]           # spend vs budget
./scripts/manage.sh user topup --user <email> --amount N  # +$N until reset
```

## Metrics

`/metrics/*` needs `X-Metrics-Key: <METRICS_KEY>`, else
`401 {"error":"unauthorized"}`. The header is stripped before proxying. A key
under 32 characters denies everything; hex only
([env-reference](env-reference.md#4-generated-secrets)).

| Path | Answer |
|---|---|
| `/metrics/targets` | `{"targets": [{"name", "kind": "vllm" \| "gpu", "node", "url"}]}` |
| `/metrics/<name>` | That target's Prometheus text; 502 if down, 404 if unknown |

- `node`: the exporter's hostname, else `node-<last octet>` (`-a`, `-b` on
  clashes).
- Names and URLs carry node addresses: treat `METRICS_KEY` as an operator
  credential.

Targets come from `.env`; a request never picks the upstream:

| Kind | From | Upstream |
|---|---|---|
| vLLM | `NODE_ENDPOINTS`, `VLLM_ENDPOINTS` | its `/metrics` |
| Image | `NODE_IMAGE_ENDPOINTS`, `IMAGE_ENDPOINTS` | vllm-omni `/health`, picture count |
| GPU | those hosts plus `NODE_HOSTS` | gpu-exporter on `GPU_EXPORTER_PORT` (9835) |

gpu-exporter reports GPU utilisation, memory, temperature, power, and node
memory and CPU. `nodes add` starts it (`setup.sh nodes exporter up|down`).
metrics-shim follows endpoint changes by itself (`deploy`, `nodes apply`,
`config`).
