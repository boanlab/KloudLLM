# API

How a client calls KloudLLM. Everything goes through the gateway
(`services/gateway/Caddyfile`) on `GATEWAY_PORT` (8080 by default):

| Path | Upstream | Authentication |
|---|---|---|
| `/v1/*` | LiteLLM, OpenAI-compatible | LiteLLM key |
| `/litellm/*` | LiteLLM root (below) | LiteLLM key; admin routes: master key |
| `/metrics/*` | metrics-shim: GPU-node Prometheus text | `X-Metrics-Key: <METRICS_KEY>` |
| `/portal*`, `/` | the [portal](portal.md) | none |
| `/health` | the gateway itself | none |

- A LiteLLM key is sent as `Authorization: Bearer sk-...`.
- `/litellm/*` is LiteLLM (served there with `SERVER_ROOT_PATH`): the admin
  API (`/key/*`, `/team/*`, `/user/*`, `/model/info`), the admin UI (`/ui/`),
  and the same `/v1/*`.
- The gateway answers 403 for LiteLLM's `/health` (which calls every
  deployment), `/health/*` other than `liveliness` and `readiness`, `/debug/*`
  and `/memory-usage*`, and so does the admin UI's health page. Run them
  inside the container:

  ```bash
  docker exec -i kloudllm-litellm python3 - <<'EOF'
  import os, urllib.request as u
  key = os.environ["LITELLM_MASTER_KEY"]
  req = u.Request("http://localhost:8000/health",
                  headers={"Authorization": "Bearer " + key})
  print(u.urlopen(req, timeout=300).read().decode())
  EOF
  ```
- `/` redirects to `/portal/`.

Anything else answers `404 {"error":"unknown path"}`. Responses stream
(`flush_interval -1`). The gateway port must only be open inside a private
network.

## Endpoints

One path serves every model of its kind; the `model` field picks the model.

| Endpoint | Kinds of model | Local example |
|---|---|---|
| `POST /v1/chat/completions` | chat; OpenRouter image and audio | `local/qwen3.8-27b` |
| `POST /v1/messages` | chat, Anthropic's format | `local/qwen3.8-27b` |
| `POST /v1/responses` | chat, OpenAI Responses | `local/qwen3.8-27b` |
| `POST /v1/embeddings` | embedding | `local/bge-m3` |
| `POST /v1/rerank` | rerank | `local/bge-reranker-v2-m3` |
| `POST /v1/audio/transcriptions` | transcription (multipart) | `local/whisper-large-v3` |
| `POST /v1/audio/speech` | speech | `local/qwen3-tts` |
| `POST /v1/images/generations` | image | `local/z-image-turbo` |
| `POST /v1/images/edits` | image editing (multipart) | `local/qwen-image-edit-2511` |
| `GET /v1/models` | the names the key may use | |

Notes:

- **chat/completions**: chat models, local and OpenRouter, plus OpenRouter's
  image and audio models.
- **messages**: Anthropic's format (Claude Code); LiteLLM translates it to chat
  completions.
- **responses**: OpenAI Responses (Codex); passed to vLLM's own
  `/v1/responses`.
- **audio/transcriptions**: multipart, `file` + `model`.
- **images/generations**: also `local/qwen-image-2512`.
- **images/edits**: multipart, `image` + `prompt`.

```bash
# an application key (manage.sh app create)
KEY=sk-...
BASE=http://<host>:8080/v1

curl -s $BASE/chat/completions \
  -H "Authorization: Bearer $KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"local/qwen3.8-27b",
       "messages":[{"role":"user","content":"안녕"}]}'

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
```

`/v1/audio/speech` answers with `Content-Type: audio/mpeg` whatever the bytes
are; ask for a format with `response_format` and trust that, not the header.

Speech request fields follow OpenAI's: `input`, `voice` (`vivian`, `ryan`,
`aiden`, `dylan`, `eric`, `ono_anna`, `serena`, `sohee`, `uncle_fu` for
`qwen3-tts`), `response_format` (`wav` default, `mp3`, `flac`, `pcm`, `opus`).

## Model names

| Name | What it is | Cost |
|---|---|---|
| `local/<id>` | A model on the GPU nodes or in `VLLM_ENDPOINTS` | 0 |
| `<provider>/<id>` | An OpenRouter model, called through OpenRouter | OpenRouter's price |
| `<provider>/<id>:free` | A free OpenRouter model | 0 |

`local/<id>` is a model from `kloudllm/models.yaml` on the GPU nodes, or a
server listed in `VLLM_ENDPOINTS` (as `local/<served name>`).

A local chat model with an OpenRouter counterpart has an **OpenRouter twin**:
the same model under its OpenRouter slug (`qwen/qwen3.8-27b` for
`local/qwen3.8-27b`), registered as a model of its own whenever
`OPENROUTER_API_KEY` is set, whether or not a node serves the local one.
KloudLLM never sends a `local/*` request to OpenRouter.

`local/<id>` exists only while a server is listed for it; several servers of
one model are one name, spread by LiteLLM (`least-busy`). Embedding, rerank,
transcription, speech and local image models have no OpenRouter route.

### `model_info`

`GET /litellm/model/info` (or `/v1/model/info`) returns each deployment's
`model_info`. KloudLLM writes these fields (the parenthesis says which models
carry them):

- `mode` (non-chat models): `embedding`, `rerank`, `audio_transcription`,
  `audio_speech`, `image_generation`.
- `kloudllm_openrouter_twin` (`local/*` chat): the twin's model name, to fall
  back to. Absent: no twin.
- `kloudllm_max_inflight` (`local/*` chat): requests running per server before
  the gate answers 429.
- `kloudllm_draws_images` / `kloudllm_edits_images` (`local/*` image):
  generates from a prompt / edits an input picture (`/v1/images/edits`).
- `kloudllm_kv_cache`, `kloudllm_engine` (`local/*` chat): KV cache dtype
  (vLLM `/metrics`) and engine version (`/version`), as the server reports
  them; absent when it does not.
- `max_input_tokens` (chat): context less 4096 tokens of headroom (local: the
  server's `max_model_len`).
- `supports_function_calling`, `supports_tool_choice`, `supports_vision`
  (chat): capabilities.
- `supports_reasoning`, `kloudllm_reasoning_efforts`,
  `kloudllm_reasoning_default`, `kloudllm_reasoning_mandatory` (OpenRouter
  models that take an effort): accepted `reasoning_effort` values, the
  default, and whether reasoning can be turned off.
- `kloudllm_run_policy`, `kloudllm_provider_pinned`, `kloudllm_quantization`,
  `kloudllm_zdr` (OpenRouter models under a
  [run policy](models.md#run-policy)): how the request is routed on
  OpenRouter.
- `input_cost_per_token`, `output_cost_per_token` (all): 0 for local and free
  models.

Each deployment's `litellm_params.api_base` comes along, so any key that reads
`/model/info` sees the node URLs; the gateway strips them only from the
`X-Litellm-Model-Api-Base` response header.

## Thinking on local models

The local chat models start with thinking off. A request turns it on, for that
request only, with any of these (`callbacks/local_thinking.py`):

| Field | On | Off |
|---|---|---|
| `reasoning_effort` (chat completions) | `low`, `medium`, `high` | `none`, `minimal` |
| `thinking` (Anthropic `/v1/messages`) | `{"type": "enabled"}`, `adaptive` | `{"type": "disabled"}` |
| `chat_template_kwargs` | `{"enable_thinking": true}` | `false` |

The reasoning comes back in `reasoning_content` (chat completions) or a
`thinking` block (`/v1/messages`). Two routes leave it off:

- **Streamed `/v1/messages`** (Claude Code): LiteLLM 1.83.7 would stream the
  reasoning inside a text block, which Claude Code rejects and then repeats
  the turn unstreamed; the switch is ignored there.
- **`/v1/responses`** (Codex): LiteLLM does not pass the switch on.

## Saturation: 429 `local_saturated`

LiteLLM would queue a request on a busy vLLM rather than fail it. The
concurrency gate (`services/litellm/callbacks/concurrency_gate.py`) polls each
local chat model's vLLM `/metrics` every `CONCURRENCY_GATE_TTL` seconds (1.5);
the model is saturated when every reachable server has
`kloudllm_max_inflight` requests running or anything waiting. A request for a
saturated model is refused before routing:

```
HTTP/1.1 429
Retry-After: 3
X-KloudLLM-Error: local_saturated

{"error": {"type": "local_saturated", "code": "429", "param": "model",
           "message": "local/qwen3.8-27b is at capacity"}}
```

`error.type` and the `X-KloudLLM-Error` header mark it: LiteLLM writes the HTTP
status into `error.code` whatever the gate sets, and its own key and team
limits (`rpm`, `tpm`) answer 429 as well. The client decides what to do: retry
after `Retry-After`, or send the same request to `kloudllm_openrouter_twin`. A
server whose `/metrics` cannot be read is left out of the verdict; with none
readable the request goes through. Embedding, rerank, transcription, speech
and image models are not gated. Settings: `CONCURRENCY_GATE_*` in
[env-reference](env-reference.md#5-litellm).

On `/v1/messages` (Anthropic format) LiteLLM drops the gate's headers: the
answer is the same 429 with `error.type` `local_saturated`, without
`Retry-After` or `X-KloudLLM-Error`.

A node that is down or erroring is LiteLLM's own retry and cooldown
(`num_retries: 2`); `router_settings.fallbacks` is empty.

## Refused fields: 400 `field_not_allowed`

Body fields that would reroute a request (`user_config`, `fallbacks` and the
other `*_fallbacks`, `mock_*`, `api_base`, `base_url`, `api_key`,
`custom_llm_provider`, `model_list`, any `*_cost_per_*` price; OpenRouter's
`models`, `route`, `provider`, `transforms`; `extra_body`) are refused
on every route before routing (`callbacks/request_guard.py`): 400, with
`error.type` `field_not_allowed`, `error.param` the field, and the header
`X-KloudLLM-Error: field_not_allowed` (not on `/v1/messages`, where LiteLLM
drops it; `error.type` is there). LiteLLM refuses some of them itself first:
`api_base` and `base_url` with 401 `auth_error` ("Rejected Request: api_base
is not allowed"), which is about the field, not the key.

## Keys

The master key (`LITELLM_MASTER_KEY`) stays with the operator. Each
application gets a team and a key bound to it:

```bash
./scripts/manage.sh app create --name kloudchat \
  [--admin] [--budget 500] [--rpm 600] [--models a,b]
# new key; the old one is revoked
./scripts/manage.sh app rotate --name kloudchat
./scripts/manage.sh app list
# revoke its keys, remove its team (and admin user) and its ledger entries
./scripts/manage.sh app delete --name kloudchat
```

- **Team**: `app-<name>`; no `--models` means every model, now and later.
- **Key**: `app-<name>-key`; the team's budget and limits apply to everything
  the application sends, and the key carries the team's `--rpm`/`--tpm`. A key
  without its own limits gets the ceiling in `upperbound_key_generate_params`
  (5000 RPM, 10M TPM). A team limit above it is capped on the key with a
  warning; raise the ceiling for more. A config still at the earlier defaults
  (500 RPM, 1M TPM) is moved to these on regeneration. User and service keys
  (`manage.sh key issue`) get 500 RPM and 1M TPM unless given `--rpm`/`--tpm`;
  a key made in the LiteLLM UI without limits gets the ceiling.
- **`--admin`**: the key's owner is user `app-<name>` with role
  `proxy_admin`.
- **Ledger**: the plaintext key is printed once and kept in
  `data/ledger/keys.json` (mode 600).

A plain app key calls the models and reads `/v1/models`, `/model/info` and
its team; LiteLLM refuses it `/user/*`, `/key/generate` and `/team/member_*`.
An application that creates its own users, keys and per-user budgets needs
`--admin`. That key can do whatever the master key can (create teams, revoke
keys), but it can be rotated or revoked without touching the master key.
LiteLLM's narrower role for this, team admin, needs an Enterprise license.

Spend is recorded per key and team: local models at 0, OpenRouter models at
their price. Prompt and response bodies are not stored
(`store_prompts_in_spend_logs: false`, enforced on every config generation).
A team with a model list (`--models`) keeps it as given; new models are not
added. `manage.sh team models --id <id> --models a,b` replaces the list
(`--models all` lifts it), and `manage.sh team sync` drops models that left
the catalogue.

## Metrics

`/metrics/*` needs `X-Metrics-Key: <METRICS_KEY>`; without it, or with another
value, the gateway answers `401 {"error":"unauthorized"}` before any upstream
is contacted, and the header is removed before proxying. Compose refuses to
start the gateway without `METRICS_KEY`, and a key under 32 characters denies
every request. Hex only (`openssl rand -hex 32`, which `gen-env.sh` does): the
value is substituted into a CEL expression.

| Path | Answer |
|---|---|
| `/metrics/targets` | the list of targets, as JSON (below) |
| `/metrics/<name>` | that target's Prometheus text |

`/metrics/targets` answers:

```json
{"targets": [{"name": "…", "kind": "vllm | gpu", "node": "…", "url": "…"}]}
```

`kind` is `vllm` or `gpu`; `node` is the exporter's hostname, else a short
label (`node-<last octet>`, with `-a`, `-b` where two nodes would share one)
for display; `url` is the server the target reads,
which the portal matches against LiteLLM's deployments. Target names and `url`
carry node addresses: `METRICS_KEY` is an operator credential. `/metrics/<name>` answers 502 when the
target does not answer, 404 for a name not in the list.

metrics-shim builds its targets from `.env`; the request never chooses an
upstream:

| Kind | Found from | Upstream |
|---|---|---|
| vLLM server | `NODE_ENDPOINTS`, `VLLM_ENDPOINTS` | that server's `/metrics` |
| Image server | `NODE_IMAGE_ENDPOINTS`, `IMAGE_ENDPOINTS` | vllm-omni (below) |
| GPU node | every host above, plus `NODE_HOSTS` | gpu-exporter (below) |

- **Image server**: vllm-omni's `/health` and picture count, reported as vLLM
  series.
- **GPU node**: gpu-exporter at `GPU_EXPORTER_PORT` (9835).

gpu-exporter reports nvidia-smi utilisation, memory, temperature and power plus
the node's memory and CPU (on GB10 the node memory is the model memory).
`node.sh install` starts it on each node (`node.sh exporter up|down` by hand).
After the endpoint settings change, `docker compose up -d metrics-shim`.
