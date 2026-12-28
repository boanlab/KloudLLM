# Portal

The users' pages, at `http://<gateway>:<GATEWAY_PORT>/portal/` (`/` redirects
there). Read-only and keyless: it shows what KloudLLM serves and how to call
it, and can neither call a model nor issue a key. Keys stay with the operator
(`manage.sh key issue`, `manage.sh app create`); `PORTAL_KEY_CONTACT` tells
users whom to ask.

| Page | What it shows |
|---|---|
| `/portal/` | Every model LiteLLM serves |
| `/portal/models/<name>` | One model, with copy-ready calls |
| `/portal/status` | Local models and each GPU node |
| `/portal/agents` | Setup for coding agents and SDK tools |
| `/portal/api` | Endpoints, authentication, model names, errors |
| `/portal/api/models` | The model data as JSON |
| `/portal/api/status` | The status data as JSON |

- **`/portal/`**: kind, live state of the local ones, context, price, tool
  calling; filters by local/OpenRouter, kind, publisher.
- **`/portal/models/<name>`**: endpoint, limits, servers and nodes, the
  OpenRouter twin and what to do on `429 local_saturated`, copy-ready curl /
  Python / JavaScript.
- **`/portal/status`**: local models (running, waiting, KV cache, nodes) and
  each GPU node (utilisation, memory, temperature, power).
- **`/portal/agents`**: setup for Claude Code, Codex, OpenCode, Aider, Continue
  and OpenAI-SDK tools, for a model picked from the list.

## Where the data comes from

- **Models**: `services/litellm/config.yaml`, the file LiteLLM loads, mounted
  read-only (its directory, since regeneration replaces the file), and
  `kloudllm/models.yaml` for the weights' repository. Re-read when either
  changes; nothing from `litellm_params` (server addresses, key references)
  reaches a page.
- **State**: metrics-shim on the internal network (no metrics key needed
  there), scraped at most every 5 s (`PORTAL_STATUS_TTL`) however many browsers
  poll; the pages refresh every 10 s. LiteLLM's `/health/liveliness` for the
  header's API light.

A local model's state follows the concurrency gate:

| State | When |
|---|---|
| `saturated` | Every answering server is full; a request now gets 429 |
| `busy` | A server is under load (below) |
| `down` | No server answers |
| `unknown` | No target list from metrics-shim (banner on every page) |
| `ok` | Otherwise; `(n/m)` when only n of m servers answer |

- **`saturated`**: chat models only. Every answering server has
  `kloudllm_max_inflight` requests running or a request waiting.
  `CONCURRENCY_GATE_CAPS` overrides the cap here as it does in the gate.
- **`busy`**: a server has requests waiting, 75 % of its cap running, or its
  KV cache 90 % full.

## Coding agents

The guides rely on two LiteLLM routes besides chat completions:

- **Claude Code** speaks Anthropic's `/v1/messages`; LiteLLM translates it to
  chat completions for vLLM (streaming and tool calls checked against LiteLLM
  1.83.7). `ANTHROPIC_BASE_URL` is the gateway without `/v1`.
  `CLAUDE_CODE_DISABLE_EXPERIMENTAL_BETAS=1` keeps Claude Code's beta fields
  out of the request. Anthropic does not support non-Claude models behind a
  gateway; quality with local models depends on the model's tool calling.
- **Codex** speaks only the Responses API (`wire_api = "responses"`). LiteLLM
  passes `/v1/responses` for `hosted_vllm/` models to vLLM's own
  `/v1/responses`, so it works as far as the node's vLLM implements it.

## Settings

`PORTAL_PUBLIC_URL`, `PORTAL_KEY_CONTACT`, `PORTAL_TITLE` in `.env`
([env-reference](env-reference.md#3-exposure-and-sizing)). The image is
`kloudllm-portal`, built from `portal/`.
